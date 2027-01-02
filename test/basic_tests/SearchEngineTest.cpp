// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <gtest/gtest.h>
#include <glaze/glaze.hpp>
#include <glaze/json/generic.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stop_token>
#include <thread>
#include <tuple>
#include <vector>
#include <oneapi/tbb/global_control.h>
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TaskSpawnCounter.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "luxir/query/AllQuery.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ProtobufSearchParser.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/server/GRPCServer.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"

using namespace luxir;
using namespace luxir::test;

namespace {
void evictFilterValues(FilterCache& cache) {
  size_t budget = cache.configuration().maxBytes;
  cache.resize(1);
  cache.resize(budget);
}

void seedWholeMembership(CollectionHelper& helper, const api::Query& wire) {
  auto req = localReq(helper.getSearchEngine());
  req->reader = helper.getIndexWriter()->snapshots.readers.getReader();
  req->schema = req->reader->schema();
  ParseView view(*req->schema, nullptr, &req->reader, req.get());
  ParseContext context(req->requestPool, *req->schema, req->arena,
      CoerceContext{}, "q", nullptr, &view);
  auto* query = ProtobufQueryParser(context).parse(wire);
  publishWholeMembershipForTests(*req->reader, *query);
}

class WholeMembershipPlanGuard {
  bool saved;

public:
  explicit WholeMembershipPlanGuard(bool disabled)
    : saved(QueryPrep::disableWholeMembershipPlanForTests) {
    QueryPrep::disableWholeMembershipPlanForTests = disabled;
  }
  ~WholeMembershipPlanGuard() {
    QueryPrep::disableWholeMembershipPlanForTests = saved;
  }
};

class TopDocsFilterFoldGuard {
  bool saved;

public:
  explicit TopDocsFilterFoldGuard(bool disabled)
    : saved(disableTopDocsFilterFold) {
    disableTopDocsFilterFold = disabled;
  }
  ~TopDocsFilterFoldGuard() {
    disableTopDocsFilterFold = saved;
  }
};

class BestFirstGuard {
  bool savedDisable;
  bool savedForce;

public:
  BestFirstGuard(bool disabled, bool force)
      : savedDisable(disableFieldSortBestFirst),
        savedForce(forceFieldSortBestFirst) {
    disableFieldSortBestFirst = disabled;
    forceFieldSortBestFirst = force;
  }
  ~BestFirstGuard() {
    disableFieldSortBestFirst = savedDisable;
    forceFieldSortBestFirst = savedForce;
  }
};

class MultiTermDenseFillGuard {
  bool saved;

public:
  explicit MultiTermDenseFillGuard(bool disabled)
    : saved(MultiTermQuery::disableDenseFillForTests) {
    MultiTermQuery::disableDenseFillForTests = disabled;
  }
  ~MultiTermDenseFillGuard() {
    MultiTermQuery::disableDenseFillForTests = saved;
  }
};

class PhraseShapeGuard {
  bool saved;

public:
  explicit PhraseShapeGuard(bool disabled)
    : saved(PhraseQuery::disableShapesForTests) {
    PhraseQuery::disableShapesForTests = disabled;
  }
  ~PhraseShapeGuard() {
    PhraseQuery::disableShapesForTests = saved;
  }
};

class NumericRangeShapeGuard {
  bool saved;

public:
  explicit NumericRangeShapeGuard(bool disabled)
    : saved(NumericPredicateQuery::disableShapesForTests) {
    NumericPredicateQuery::disableShapesForTests = disabled;
  }
  ~NumericRangeShapeGuard() {
    NumericPredicateQuery::disableShapesForTests = saved;
  }
};

class WindowFillSpanScaleGuard {
  int64_t saved;

public:
  explicit WindowFillSpanScaleGuard(int64_t scale)
    : saved(BooleanQuery::windowFillSpanScaleForTests) {
    BooleanQuery::windowFillSpanScaleForTests = scale;
  }
  ~WindowFillSpanScaleGuard() {
    BooleanQuery::windowFillSpanScaleForTests = saved;
  }
};

class CountDenseThresholdGuard {
  int32_t savedDense;
  int32_t savedTermTail;

public:
  explicit CountDenseThresholdGuard(int32_t inverse)
    : savedDense(BooleanQuery::ConjunctionBulkScorer::
                     denseThresholdInverseForTests),
      savedTermTail(BooleanQuery::ConjunctionBulkScorer::
                        termTailDenseThresholdInverseForTests) {
    BooleanQuery::ConjunctionBulkScorer::denseThresholdInverseForTests =
        inverse;
    BooleanQuery::ConjunctionBulkScorer::termTailDenseThresholdInverseForTests =
        inverse;
  }
  ~CountDenseThresholdGuard() {
    BooleanQuery::ConjunctionBulkScorer::denseThresholdInverseForTests =
        savedDense;
    BooleanQuery::ConjunctionBulkScorer::termTailDenseThresholdInverseForTests =
        savedTermTail;
  }
};

class FilterClauseCountGuard {
  bool saved;

public:
  explicit FilterClauseCountGuard(bool disabled)
    : saved(BooleanQuery::disableFilterClauseCountForTests) {
    BooleanQuery::disableFilterClauseCountForTests = disabled;
  }
  ~FilterClauseCountGuard() {
    BooleanQuery::disableFilterClauseCountForTests = saved;
  }
};

class FilteredDisjunctionBatchGuard {
  bool saved;

public:
  explicit FilteredDisjunctionBatchGuard(bool disabled)
    : saved(BooleanQuery::disableFilteredDisjunctionBatchForTests) {
    BooleanQuery::disableFilteredDisjunctionBatchForTests = disabled;
  }
  ~FilteredDisjunctionBatchGuard() {
    BooleanQuery::disableFilteredDisjunctionBatchForTests = saved;
  }
};

class FilteredConjunctionBatchGuard {
  bool saved;

public:
  explicit FilteredConjunctionBatchGuard(bool disabled)
    : saved(BooleanQuery::disableFilteredConjunctionBatchForTests) {
    BooleanQuery::disableFilteredConjunctionBatchForTests = disabled;
  }
  ~FilteredConjunctionBatchGuard() {
    BooleanQuery::disableFilteredConjunctionBatchForTests = saved;
  }
};

class IntegratedFilteredCountGuard {
  bool saved;

public:
  explicit IntegratedFilteredCountGuard(bool disabled)
    : saved(BooleanQuery::disableIntegratedFilteredCountForTests) {
    BooleanQuery::disableIntegratedFilteredCountForTests = disabled;
  }
  ~IntegratedFilteredCountGuard() {
    BooleanQuery::disableIntegratedFilteredCountForTests = saved;
  }
};

class ExactTermCountGuard {
  bool saved;

public:
  explicit ExactTermCountGuard(bool disabled)
    : saved(BooleanQuery::disableExactTermCountForTests) {
    BooleanQuery::disableExactTermCountForTests = disabled;
  }
  ~ExactTermCountGuard() {
    BooleanQuery::disableExactTermCountForTests = saved;
  }
};

class FilteredDisjunctionCountCompactionGuard {
  bool saved;

public:
  explicit FilteredDisjunctionCountCompactionGuard(bool disabled)
    : saved(BooleanQuery::
        disableFilteredDisjunctionCountCompactionForTests) {
    BooleanQuery::disableFilteredDisjunctionCountCompactionForTests = disabled;
  }
  ~FilteredDisjunctionCountCompactionGuard() {
    BooleanQuery::disableFilteredDisjunctionCountCompactionForTests = saved;
  }
};

class TopKCountCompositionGuard {
  bool saved;
  int32_t savedDensityInverse;

public:
  TopKCountCompositionGuard(bool disabled, int32_t densityInverse)
    : saved(disableTopKCountComposition),
      savedDensityInverse(
          TopDocsReq::exactCountTopKMinCandidateDensityInverseForTests) {
    disableTopKCountComposition = disabled;
    TopDocsReq::exactCountTopKMinCandidateDensityInverseForTests =
        densityInverse;
  }
  ~TopKCountCompositionGuard() {
    disableTopKCountComposition = saved;
    TopDocsReq::exactCountTopKMinCandidateDensityInverseForTests =
        savedDensityInverse;
  }
};

class SparseExactCountSinglePassGuard {
  bool savedDisabled;
  int32_t savedDensityInverse;

public:
  SparseExactCountSinglePassGuard(
      bool disabled, int32_t densityInverse =
          TopDocsReq::
              kExactCountTopKSparseFilterSinglePassDensityInverse)
    : savedDisabled(
          TopDocsReq::
              disableExactCountTopKSparseFilterSinglePassForTests),
      savedDensityInverse(
          TopDocsReq::
              exactCountTopKSparseFilterSinglePassDensityInverseForTests) {
    TopDocsReq::disableExactCountTopKSparseFilterSinglePassForTests =
        disabled;
    TopDocsReq::
        exactCountTopKSparseFilterSinglePassDensityInverseForTests =
            densityInverse;
  }

  ~SparseExactCountSinglePassGuard() {
    TopDocsReq::disableExactCountTopKSparseFilterSinglePassForTests =
        savedDisabled;
    TopDocsReq::
        exactCountTopKSparseFilterSinglePassDensityInverseForTests =
            savedDensityInverse;
  }
};

class SparseFilteredTopKRerouteGuard {
  bool savedDisabled;
  bool savedUnionDisabled;
  std::array<int32_t, 3> savedDensityInverse;
  std::array<int32_t, 3> savedUnionDensityInverse;

public:
  explicit SparseFilteredTopKRerouteGuard(
      bool disabled, bool unionDisabled = false,
      std::array<int32_t, 3> densityInverse =
          TopDocsReq::kSparseFilteredTopKDensityInverse,
      std::array<int32_t, 3> unionDensityInverse =
          TopDocsReq::kSparseFilteredTopKUnionDensityInverse)
    : savedDisabled(TopDocsReq::disableSparseFilteredTopKRerouteForTests),
      savedUnionDisabled(
          TopDocsReq::disableSparseFilteredTopKUnionForTests),
      savedDensityInverse(
          TopDocsReq::sparseFilteredTopKDensityInverseForTests),
      savedUnionDensityInverse(
          TopDocsReq::sparseFilteredTopKUnionDensityInverseForTests) {
    TopDocsReq::disableSparseFilteredTopKRerouteForTests = disabled;
    TopDocsReq::disableSparseFilteredTopKUnionForTests = unionDisabled;
    TopDocsReq::sparseFilteredTopKDensityInverseForTests = densityInverse;
    TopDocsReq::sparseFilteredTopKUnionDensityInverseForTests =
        unionDensityInverse;
  }

  ~SparseFilteredTopKRerouteGuard() {
    TopDocsReq::disableSparseFilteredTopKRerouteForTests =
        savedDisabled;
    TopDocsReq::disableSparseFilteredTopKUnionForTests =
        savedUnionDisabled;
    TopDocsReq::sparseFilteredTopKDensityInverseForTests =
        savedDensityInverse;
    TopDocsReq::sparseFilteredTopKUnionDensityInverseForTests =
        savedUnionDensityInverse;
  }
};

std::vector<std::string> resultIds(const LocalReq& req, std::string_view opName) {
  std::vector<std::string> out;
  const auto* docs = req.docList(opName);
  if (docs == nullptr) return out;
  const auto* column = docs->columns.find("id");
  if (column == nullptr) return out;
  const auto* ids = std::get_if<api::ColStr>(&column->kind);
  if (ids == nullptr) return out;
  for (auto id : ids->v) out.emplace_back(id);
  return out;
}

void appendRawFilter(OpCursor& cursor, const api::Query& query) {
  auto& topDocs = std::get<api::TopDocs>(cursor.rawOp().kind);
  auto old = topDocs.filter;
  api::Filter* filters =
      api::build::allocArray(topDocs.filter, old.size() + 1, cursor.mr());
  std::copy(old.begin(), old.end(), filters);
  auto* stored = (api::Query*)cursor.mr().allocate(
      sizeof(api::Query), alignof(api::Query));
  new (stored) api::Query(query);
  filters[old.size()].query = stored;
}

void appendRoutedFilter(
    OpCursor& cursor, const api::Query& query,
    std::span<const std::string> exceptOps) {
  auto& topDocs = std::get<api::TopDocs>(cursor.rawOp().kind);
  auto old = topDocs.filter;
  api::Filter* filters =
      api::build::allocArray(topDocs.filter, old.size() + 1, cursor.mr());
  std::copy(old.begin(), old.end(), filters);
  auto* stored = (api::Query*) cursor.mr().allocate(
      sizeof(api::Query), alignof(api::Query));
  new (stored) api::Query(query);
  auto& filter = filters[old.size()];
  filter.query = stored;
  auto* except = api::build::allocArray(
      filter.except_ops, exceptOps.size(), cursor.mr());
  for (size_t i = 0; i < exceptOps.size(); i++) {
    except[i] = api::build::arenaStr(cursor.mr(), exceptOps[i]);
  }
}

void setResetDomain(
    OpCursor& cursor, const api::Query& query,
    bool applyParentFilters = false) {
  auto& domain = cursor.rawOp().domain.emplace();
  auto* stored = (api::Query*) cursor.mr().allocate(
      sizeof(api::Query), alignof(api::Query));
  new (stored) api::Query(query);
  domain.query = stored;
  if (applyParentFilters) domain.apply_parent_filters = true;
}

void appendDomainFilter(OpCursor& cursor, const api::Query& query) {
  auto& domain = cursor.rawOp().domain.has_value()
      ? *cursor.rawOp().domain : cursor.rawOp().domain.emplace();
  auto old = domain.filter;
  api::Query* filters =
      api::build::allocArray(domain.filter, old.size() + 1, cursor.mr());
  std::copy(old.begin(), old.end(), filters);
  filters[old.size()] = query;
}

api::Query stringAnyOfQuery(
    std::pmr::memory_resource& mr, std::string_view field,
    std::initializer_list<std::string_view> values) {
  api::Query query;
  auto& anyOf = query.kind.emplace<api::AnyOfQuery>();
  anyOf.field = api::build::arenaStr(mr, field);
  auto* sequence = api::build::allocMessage<api::Val>(mr);
  auto& strings = sequence->kind.emplace<api::ArrStr>();
  auto* stored = api::build::allocArray(strings.v, values.size(), mr);
  size_t i = 0;
  for (std::string_view value : values) {
    stored[i++] = api::build::arenaStr(mr, value);
  }
  anyOf.values = sequence;
  return query;
}

std::map<std::string, float> resultScoreMap(const LocalReq& req,
                                             std::string_view opName) {
  std::map<std::string, float> out;
  const auto* docs = req.docList(opName);
  if (docs == nullptr) return out;
  const auto* idColumn = docs->columns.find("id");
  const auto* scoreColumn = docs->columns.find("_score_");
  if (idColumn == nullptr || scoreColumn == nullptr) return out;
  const auto* ids = std::get_if<api::ColStr>(&idColumn->kind);
  const auto* scores = std::get_if<api::ColFloat>(&scoreColumn->kind);
  if (ids == nullptr || scores == nullptr || ids->v.size() != scores->v.size()) return out;
  for (size_t i = 0; i < ids->v.size(); i++) {
    out.emplace(std::string(ids->v[i]), scores->v[i]);
  }
  return out;
}

std::map<std::string, int64_t> facetMap(const api::FacetResult& facet) {
  std::map<std::string, int64_t> out;
  if (!facet.bucket_ids.has_value()) return out;
  const auto* ids = std::get_if<api::ColStr>(&facet.bucket_ids->kind);
  if (ids == nullptr || ids->v.size() != facet.counts.size()) return out;
  for (size_t i = 0; i < ids->v.size(); i++) {
    out.emplace(std::string(ids->v[i]), facet.counts[i]);
  }
  return out;
}

std::map<std::string, int64_t> resultFacetMap(
    const api::DocList& docs, std::string_view facetName) {
  const auto* value = docs.ops.find(facetName);
  if (value == nullptr) return {};
  const auto* facet = std::get_if<api::FacetResult>(&(*value)->kind);
  return facet == nullptr ? std::map<std::string, int64_t>{}
                          : facetMap(*facet);
}

std::map<std::string, int64_t> resultFacetMap(const LocalReq& req,
                                               std::string_view opName,
                                               std::string_view facetName) {
  const auto* docs = req.docList(opName);
  return docs == nullptr
      ? std::map<std::string, int64_t>{}
      : resultFacetMap(*docs, facetName);
}

void expectSameScoreMap(const std::map<std::string, float>& expected,
                        const std::map<std::string, float>& actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (const auto& [id, expectedScore] : expected) {
    auto found = actual.find(id);
    ASSERT_NE(found, actual.end()) << id;
    float scale = std::max({std::fabs(expectedScore), std::fabs(found->second), 1.0f});
    EXPECT_NEAR(expectedScore, found->second, 1e-6f * scale) << id;
  }
}

// Composition promises the exhaustive scores themselves, not just close ones.
void expectBitIdenticalScoreMap(const std::map<std::string, float>& expected,
                                const std::map<std::string, float>& actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (const auto& [id, expectedScore] : expected) {
    auto found = actual.find(id);
    ASSERT_NE(found, actual.end()) << id;
    EXPECT_EQ(std::bit_cast<uint32_t>(expectedScore),
              std::bit_cast<uint32_t>(found->second)) << id;
  }
}

// FieldFacet.missing has no fluent OpCursor setter; reach through the raw op.
OpCursor& facetMissing(OpCursor& cur) {
  std::get<luxir::api::FieldFacet>(cur.rawOp().kind).missing = true;
  return cur;
}

void selectFacetValue(OpCursor& cursor, std::string_view value) {
  auto* sequence = api::build::allocMessage<api::Val>(cursor.mr());
  auto& strings = sequence->kind.emplace<api::ArrStr>();
  auto* selected = api::build::allocArray(strings.v, 1, cursor.mr());
  selected[0] = api::build::arenaStr(cursor.mr(), value);
  std::get<api::FieldFacet>(cursor.rawOp().kind).selected = sequence;
}

enum class FilteredCountShape {
  TERM,
  INTERSECTION,
  UNION,
  PHRASE,
};

std::string_view filteredCountShapeName(FilteredCountShape shape) {
  switch (shape) {
    case FilteredCountShape::TERM: return "term";
    case FilteredCountShape::INTERSECTION: return "intersection";
    case FilteredCountShape::UNION: return "union";
    case FilteredCountShape::PHRASE: return "phrase";
  }
  std::unreachable();
}

api::Query filteredCountBody(std::pmr::memory_resource& mr,
                             FilteredCountShape shape) {
  switch (shape) {
    case FilteredCountShape::TERM:
      return qb::match(mr, "body_w", "alpha");
    case FilteredCountShape::INTERSECTION:
      return qb::boolean(mr,
          {qb::match(mr, "body_w", "alpha"),
           qb::match(mr, "body_w", "beta")});
    case FilteredCountShape::UNION:
      return qb::boolean(mr, {},
          {qb::match(mr, "body_w", "beta"),
           qb::match(mr, "body_w", "gamma")});
    case FilteredCountShape::PHRASE:
      return qb::phraseWords(mr, "body_w", {"quick", "fox"});
  }
  std::unreachable();
}

class SkipStatsGuard {
  bool saved;

public:
  SkipStatsGuard() : saved(SkipStats::enabled) {
    SkipStats::enabled = true;
    SkipStats::reset();
  }

  ~SkipStatsGuard() {
    SkipStats::enabled = saved;
  }
};

struct WholeCountRun {
  int64_t found = 0;
  int64_t hits = 0;
  int64_t builds = 0;
  int64_t bypasses = 0;
  int64_t constants = 0;
  int64_t fallbackSuppliers = 0;
  bool docsEmpty = false;
  bool hasScoreValues = false;
  int64_t weightSkips = 0;
  int64_t contextsCreated = 0;
  int64_t contextsOmitted = 0;
  int64_t cardinalityCounts = 0;
};

using WholeCountQueryBuilder =
    std::function<api::Query(std::pmr::memory_resource&)>;

WholeCountRun runWholeCount(
    SearchEngine& engine, std::string_view collection,
    const WholeCountQueryBuilder& buildQuery, bool getScores = false,
    bool forcePrepare = false) {
  auto req = localReq(engine);
  req->testForcePrepare = forcePrepare;
  req->collection(collection);
  auto& topDocs = req->topDocs("q").countLimit().limit(0);
  if (getScores) topDocs.getScores();
  topDocs.rawQuery() = buildQuery(topDocs.mr());

  SkipStatsGuard stats;
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  const auto* docs = req->docList("q");
  bool hasScoreValues = false;
  if (docs != nullptr) {
    const auto* scoreColumn = docs->columns.find("_score_");
    if (scoreColumn != nullptr) {
      const auto* scores = std::get_if<api::ColFloat>(&scoreColumn->kind);
      hasScoreValues = scores != nullptr && !scores->v.empty();
    }
  }
  return {
    req->getMatchCount("q"),
    SkipStats::wholeCountHits,
    SkipStats::wholeCountBuilds,
    SkipStats::wholeCountBypasses,
    SkipStats::wholeCountConstant,
    SkipStats::wholeCountFallbackSuppliers,
    req->getDocs("q").empty(),
    hasScoreValues,
    SkipStats::cacheFirstMembershipWeightSkips,
    SkipStats::queryContextsCreated,
    SkipStats::cacheFirstQueryContextsOmitted,
    SkipStats::wholeMembershipCardinalityCounts,
  };
}

enum class WholeTopKFamily {
  TERM,
  INTERSECTION,
  UNION,
  PHRASE,
  BOOSTED,
};

api::Query wholeTopKQuery(std::pmr::memory_resource& mr,
                          WholeTopKFamily family,
                          std::string_view key, bool constant) {
  std::string a = std::string(key) + "a";
  std::string b = std::string(key) + "b";
  api::Query query;
  switch (family) {
    case WholeTopKFamily::TERM:
      query = qb::match(mr, "body_w", a);
      break;
    case WholeTopKFamily::INTERSECTION:
      query = qb::boolean(
          mr, {qb::match(mr, "body_w", a),
               qb::match(mr, "body_w", b)});
      break;
    case WholeTopKFamily::UNION:
      query = qb::boolean(
          mr, {}, {qb::match(mr, "body_w", a),
                   qb::match(mr, "body_w", b)});
      break;
    case WholeTopKFamily::PHRASE:
      query = qb::phraseText(mr, "body_w", a + " " + b);
      break;
    case WholeTopKFamily::BOOSTED:
      query = qb::boost(mr, qb::match(mr, "body_w", a), 2.25f);
      break;
  }
  return constant ? qb::constantScore(mr, query, 3.25f) : query;
}

struct WholeTopKRun {
  int64_t found = 0;
  std::vector<std::string> ids;
  std::map<std::string, float> scores;
  int64_t hits = 0;
  int64_t builds = 0;
  int64_t bypasses = 0;
  int64_t constants = 0;
  int64_t fallbackSuppliers = 0;
  int64_t compositions = 0;
  int64_t profitabilityRejects = 0;
  int64_t bulkFallbacks = 0;
  int64_t sparseReroutes = 0;
  int64_t maxScoreOuterWindows = 0;
  int64_t maxScoreBufferCompactions = 0;
  int64_t maxScoreDeadOuterJumps = 0;
  int64_t cacheFirstCountWeightSkips = 0;
  int64_t cacheFirstConstantWeightSkips = 0;
  int64_t cacheFirstRankingWeights = 0;
  int64_t contextsCreated = 0;
  int64_t contextsOmitted = 0;
  int64_t localCounts = 0;
  int64_t cardinalityCounts = 0;
};

WholeTopKRun runWholeTopK(
    SearchEngine& engine, std::string_view collection,
    WholeTopKFamily family, std::string_view key, int64_t limit,
    bool constant = false, bool exactCount = true) {
  auto req = localReq(engine);
  req->collection(collection);
  auto& topDocs = req->topDocs("q").getScores().fields({"id"}).limit(limit);
  if (exactCount) topDocs.countLimit();
  topDocs.rawQuery() = wholeTopKQuery(
      topDocs.mr(), family, key, constant);

  SkipStatsGuard stats;
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return {
    exactCount ? req->getMatchCount("q") : -1,
    resultIds(*req, "q"),
    resultScoreMap(*req, "q"),
    SkipStats::wholeTopKCountHits,
    SkipStats::wholeTopKCountBuilds,
    SkipStats::wholeTopKCountBypasses,
    SkipStats::wholeTopKCountConstant,
    SkipStats::wholeTopKCountFallbackSuppliers,
    SkipStats::exactCountTopKCompositions,
    SkipStats::exactCountTopKProfitabilityRejects,
    SkipStats::exactCountTopKBulkFallbacks,
    SkipStats::sparseFilteredTopKReroutes,
    SkipStats::maxScoreOuterWindows,
    SkipStats::maxScoreBufferCompactions,
    SkipStats::maxScoreDeadOuterJumps,
    SkipStats::cacheFirstTopKCountWeightSkips,
    SkipStats::cacheFirstConstantTopKWeightSkips,
    SkipStats::cacheFirstTopKRankingWeights,
    SkipStats::queryContextsCreated,
    SkipStats::cacheFirstQueryContextsOmitted,
    SkipStats::wholeTopKCountLocalCounts,
    SkipStats::wholeMembershipCardinalityCounts,
  };
}

void expectSameWholeTopK(const WholeTopKRun& expected,
                         const WholeTopKRun& actual) {
  EXPECT_EQ(expected.found, actual.found);
  EXPECT_EQ(expected.ids, actual.ids);
  expectSameScoreMap(expected.scores, actual.scores);
}

struct ResidentExactDomainRun {
  int64_t found = -1;
  std::vector<std::string> ids;
  std::map<std::string, float> scores;
  std::map<std::string, int64_t> facets;
  double avg = std::numeric_limits<double>::quiet_NaN();
  double sum = std::numeric_limits<double>::quiet_NaN();
  int64_t exactWeightSkips = 0;
  int64_t constantWeightSkips = 0;
  int64_t docSetCollections = 0;
  int64_t streamFallbacks = 0;
  int64_t contextsCreated = 0;
  int64_t contextsOmitted = 0;
};

ResidentExactDomainRun runResidentExactDomain(
    SearchEngine& engine, std::string_view collection,
    std::string_view key, int64_t limit, bool constant,
    bool getNumber, bool withFacet, bool withStats) {
  auto req = localReq(engine);
  req->collection(collection);
  auto& topDocs = req->topDocs("q").getScores().fields({"id"}).limit(limit);
  if (getNumber) topDocs.countLimit();
  std::string phrase = std::string(key) + "a " + std::string(key) + "b";
  auto query = qb::phraseText(topDocs.mr(), "body_w", phrase);
  topDocs.rawQuery() = constant
      ? qb::constantScore(topDocs.mr(), query, 3.25f)
      : query;
  topDocs.matchFilter("filter_w", "selected");
  if (withFacet) topDocs.facet("groups", "group_s").limit(-1);
  if (withStats) {
    topDocs.avg("avg", "value_i");
    topDocs.sum("sum", "value_i");
  }

  ResidentExactDomainRun result;
  {
    SkipStatsGuard stats;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    result.exactWeightSkips =
        SkipStats::cacheFirstExactDomainWeightSkips;
    result.constantWeightSkips =
        SkipStats::cacheFirstConstantTopKWeightSkips;
    result.docSetCollections = SkipStats::exactDomainDocSetCollections;
    result.streamFallbacks = SkipStats::exactDomainStreamFallbacks;
    result.contextsCreated = SkipStats::queryContextsCreated;
    result.contextsOmitted = SkipStats::cacheFirstQueryContextsOmitted;
  }
  if (getNumber) result.found = req->getMatchCount("q");
  result.ids = resultIds(*req, "q");
  result.scores = resultScoreMap(*req, "q");
  if (withFacet) {
    result.facets = resultFacetMap(*req, "q", "groups");
  }
  if (withStats) {
    const auto* docs = req->docList("q");
    EXPECT_NE(docs, nullptr);
    if (docs != nullptr) {
      result.avg = docs->ops.at("avg")->asDouble();
      result.sum = (double)docs->ops.at("sum")->asInt();
    }
  }
  return result;
}

void expectSameResidentExactDomain(
    const ResidentExactDomainRun& expected,
    const ResidentExactDomainRun& actual) {
  EXPECT_EQ(expected.found, actual.found);
  EXPECT_EQ(expected.ids, actual.ids);
  expectSameScoreMap(expected.scores, actual.scores);
  EXPECT_EQ(expected.facets, actual.facets);
  if (!std::isnan(expected.avg)) {
    EXPECT_DOUBLE_EQ(expected.avg, actual.avg);
  }
  if (!std::isnan(expected.sum)) {
    EXPECT_DOUBLE_EQ(expected.sum, actual.sum);
  }
}

struct WholeFieldSortRun {
  std::vector<std::string> ids;
  std::optional<int64_t> found;
  int64_t hits = 0;
  int64_t builds = 0;
  int64_t bypasses = 0;
  int64_t constants = 0;
  int64_t fallbackSuppliers = 0;
  int64_t cachedBestFirst = 0;
  int64_t ladderFallbacks = 0;
  int64_t bestFirst = 0;
  int64_t seeded = 0;
  int64_t bulk = 0;
  int64_t weightSkips = 0;
  int64_t contextsCreated = 0;
  int64_t contextsOmitted = 0;
  int64_t phraseVerifies = 0;
};

enum class WholeFieldSortQueryShape : uint8_t {
  STANDARD,
  MULTITERM_CONJUNCTION,
  MAND_OPT,
  FILTER_SINGLETON,
  CONJ_OPT,
};

WholeFieldSortRun runWholeFieldSort(
    SearchEngine& engine, std::string_view collection,
    std::string_view key, std::string_view sort,
    qb::SortDir direction, int64_t limit = 7,
    bool exactCount = true, bool getScores = false,
    bool forceBestFirst = false, bool withSubOp = false,
    bool twoPhase = false, bool optionalTwoPhase = false,
    WholeFieldSortQueryShape queryShape =
        WholeFieldSortQueryShape::STANDARD) {
  auto req = localReq(engine);
  req->collection(collection);
  auto& topDocs = req->topDocs("q").fields({"id"}).limit(limit);
  if (exactCount) topDocs.countLimit();
  if (getScores) topDocs.getScores();
  std::string a = std::string(key) + "a";
  std::string b = std::string(key) + "b";
  if (queryShape == WholeFieldSortQueryShape::MULTITERM_CONJUNCTION) {
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(),
        {qb::match(topDocs.mr(), "body_w", a),
         qb::prefix(topDocs.mr(), "body_w", b)});
  } else if (queryShape == WholeFieldSortQueryShape::MAND_OPT) {
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {qb::match(topDocs.mr(), "body_w", a)},
        {qb::match(topDocs.mr(), "body_w", b)});
  } else if (queryShape == WholeFieldSortQueryShape::FILTER_SINGLETON) {
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {}, {qb::match(topDocs.mr(), "body_w", b)}, {},
        {qb::match(topDocs.mr(), "body_w", a)});
  } else if (queryShape == WholeFieldSortQueryShape::CONJ_OPT) {
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(),
        {qb::match(topDocs.mr(), "body_w", a),
         qb::match(topDocs.mr(), "body_w", b)},
        {qb::match(topDocs.mr(), "body_w", a)});
  } else if (optionalTwoPhase) {
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {},
        {qb::phraseText(topDocs.mr(), "body_w", a + " " + b),
         qb::match(topDocs.mr(), "body_w", a)});
  } else if (twoPhase) {
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(),
        {qb::phraseText(topDocs.mr(), "body_w", a + " " + b),
         qb::match(topDocs.mr(), "body_w", a)});
  } else if (forceBestFirst) {
    // The forced tests exercise cache-backed best-first, so use a docs-only
    // shape that is eligible for that route. The fixture terms co-occur, which
    // keeps the result oracle identical to the ordinary conjunction shape.
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {}, {qb::match(topDocs.mr(), "body_w", a),
                           qb::match(topDocs.mr(), "body_w", b)});
  } else {
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {qb::match(topDocs.mr(), "body_w", a),
                       qb::match(topDocs.mr(), "body_w", b)});
  }
  qb::sort(topDocs, sort, direction);
  if (withSubOp) topDocs.facet("groups", "group_s").limit(-1);

  BestFirstGuard bestFirstGuard(false, forceBestFirst);
  SkipStatsGuard stats;
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  const auto* docs = req->docList("q");
  return {
    resultIds(*req, "q"),
    docs == nullptr ? std::optional<int64_t>{} : docs->found,
    SkipStats::wholeFieldSortHits,
    SkipStats::wholeFieldSortBuilds,
    SkipStats::wholeFieldSortBypasses,
    SkipStats::wholeFieldSortConstant,
    SkipStats::wholeFieldSortFallbackSuppliers,
    SkipStats::wholeFieldSortBestFirstActivations,
    SkipStats::wholeFieldSortLadderFallbacks,
    SkipStats::fieldSortBestFirstActivations,
    SkipStats::fieldSortSeededActivations,
    SkipStats::fieldSortBulkCollections,
    SkipStats::cacheFirstFieldSortWeightSkips,
    SkipStats::queryContextsCreated,
    SkipStats::cacheFirstQueryContextsOmitted,
    SkipStats::phraseVerifies,
  };
}

void expectSameWholeFieldSort(const WholeFieldSortRun& expected,
                              const WholeFieldSortRun& actual) {
  EXPECT_EQ(expected.ids, actual.ids);
  EXPECT_EQ(expected.found, actual.found);
}

void indexWholeFieldSortDocs(CollectionHelper& helper) {
  struct Membership {
    std::string_view key;
    int32_t period;
  };
  constexpr std::array memberships{
    Membership{"s4nba", 2}, Membership{"s4nbd", 2},
    Membership{"s4naa", 64}, Membership{"s4nad", 64},
    Membership{"s4sba", 2}, Membership{"s4sbd", 2},
    Membership{"s4saa", 64}, Membership{"s4sad", 64},
    Membership{"s4econ", 2}, Membership{"s4expr", 2},
    Membership{"s4nocount", 2}, Membership{"s4getscores", 2},
    Membership{"s4scoresort", 2}, Membership{"s4scoreexpr", 2},
    Membership{"s4subop", 2}, Membership{"s4fusion", 2},
    Membership{"s4backoff", 2}, Membership{"s4multi", 2},
    Membership{"s4doc", 2}, Membership{"s4gate", 2},
    Membership{"s4phrase", 2}, Membership{"s4resident", 2},
  };
  for (int32_t segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int32_t local = 0; local < 256; local++) {
      std::string body = "base";
      for (const Membership& membership : memberships) {
        if ((local % membership.period) != 0) continue;
        body += " ";
        body += membership.key;
        body += "a ";
        body += membership.key;
        body += "b";
      }
      int32_t global = segment * 256 + local;
      std::string id = "s4_" + std::to_string(segment)
          + "_" + std::to_string(local);
      Doc doc = flatdoc(
          "id", id, "body_w", body,
          "sort_i", (int64_t)((global * 37) % 17),
          "multi_is", vec_i(global % 10, (global * 7) % 13),
          "keep_s", (local % 4) == 0 ? "yes" : "no",
          "group_s", (global & 1) == 0 ? "even" : "odd");
      if ((local % 19) != 0) {
        doc.push_back(NameVal{
            "sort_s", std::format("v{:02}", (global * 11) % 23)});
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteByIds(
      {"s4_0_0", "s4_1_64"}, UpdateMessage::COMMIT).success);
}

struct SparseFilteredTopKResult {
  std::vector<std::string> ids;
  std::map<std::string, float> scores;
  int64_t reroutes;
  int64_t unionReroutes;
  int64_t densityRejects;
  int64_t shapeRejects;
  int64_t disjunctionBatchScoreWindows;
  int64_t wholeHits;
  int64_t wholeBuilds;
  int64_t wholeBypasses;
  int64_t wholeFallbackSuppliers;
  int64_t exactCompositions;
  int64_t exactProfitabilityRejects;
  int64_t exactBulkFallbacks;
};

void indexSparseFilteredTopKDocs(CollectionHelper& helper) {
  constexpr int32_t nDocs = 1024;
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  for (int32_t doc = 0; doc < nDocs; doc++) {
    std::string filter;
    if ((doc % 128) == 0) filter += "sparse ";
    if ((doc % 48) == 0) filter += "between ";
    if ((doc & 1) == 0) filter += "dense";
    std::string body = "alpha beta quick fox";
    if ((doc % 3) == 0) body += " gamma";
    docs.push_back(flatdoc(
        "id", "reroute_" + std::to_string(doc),
        "body_w", body,
        "filter_w", filter));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
}

SparseFilteredTopKResult runSparseFilteredTopK(
    SearchEngine& engine, std::string_view collection,
    FilteredCountShape shape, std::string_view filter, int64_t topCount,
    bool exact = false) {
  auto req = localReq(engine);
  req->collection(collection);
  auto& cur = req->topDocs("q").getScores().fields({"id"}).limit(topCount);
  if (exact) cur.countLimit();
  cur.rawQuery() = filteredCountBody(cur.mr(), shape);
  if (!filter.empty()) {
    cur.matchFilter("filter_w", filter);
  }
  SkipStatsGuard statsGuard;
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return {
    resultIds(*req, "q"),
    resultScoreMap(*req, "q"),
    SkipStats::sparseFilteredTopKReroutes,
    SkipStats::sparseFilteredTopKUnionReroutes,
    SkipStats::sparseFilteredTopKDensityRejects,
    SkipStats::sparseFilteredTopKShapeRejects,
    SkipStats::filteredDisjBatchScoreWindows,
    SkipStats::wholeTopKCountHits,
    SkipStats::wholeTopKCountBuilds,
    SkipStats::wholeTopKCountBypasses,
    SkipStats::wholeTopKCountFallbackSuppliers,
    SkipStats::exactCountTopKCompositions,
    SkipStats::exactCountTopKProfitabilityRejects,
    SkipStats::exactCountTopKBulkFallbacks,
  };
}

struct FilteredCountResult {
  int64_t count;
  int64_t denseWindows;
  int64_t disjGroupWindows;
  int64_t sparseFallbacks;
  int64_t bulkFillCalls;
  int64_t docsOnlyWordProbeAdvances;
  int64_t tfreqBlocksDecoded;
  int64_t filteredDisjBatchEngagements;
  int64_t filteredDisjBatchPostingsFeedEngagements;
  int64_t filteredDisjBatchCountWindows;
  int64_t filteredDisjBatchScoreWindows;
  int64_t filteredConjBatchCountWindows;
  int64_t filteredCountCandidateAdmits;
  int64_t filteredCountCandidateDenseLatchBacks;
  int64_t ownedFilterMaterializations;
  int64_t ownedFilterServes;
  int64_t exactTermCountBatches;
};

enum class FilteredCountPath {
  FOLDED,
  PLAIN_INTERSECTION,
  MATERIALIZED,
};

FilteredCountResult runFilteredCount(SearchEngine& engine,
                                     FilteredCountShape shape,
                                     std::string_view filterTerm,
                                     FilteredCountPath path,
                                     std::string_view collection = "main") {
  auto req = localReq(engine);
  req->collection(collection);
  auto& cur = req->topDocs("q").countLimit().limit(0);
  api::Query body = filteredCountBody(cur.mr(), shape);
  if (path == FilteredCountPath::PLAIN_INTERSECTION) {
    cur.rawQuery() = qb::boolean(cur.mr(),
        {body, qb::match(cur.mr(), "filter_w", filterTerm)});
  } else {
    cur.rawQuery() = body;
    cur.matchFilter("filter_w", filterTerm);
  }

  SkipStatsGuard statsGuard;
  {
    WholeMembershipPlanGuard wholeGuard(true);
    TopDocsFilterFoldGuard foldGuard(path == FilteredCountPath::MATERIALIZED);
    req->execute(false);
  }
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return {
    req->getMatchCount("q"),
    SkipStats::conjDenseCountWindows,
    SkipStats::conjDisjGroupCountWindows,
    SkipStats::conjCountFallbacks,
    SkipStats::countBulkFillCalls,
    SkipStats::docsOnlyWordProbeAdvances,
    SkipStats::tfreqBlocksDecoded,
    SkipStats::filteredDisjBatchEngagements,
    SkipStats::filteredDisjBatchPostingsFeedEngagements,
    SkipStats::filteredDisjBatchCountWindows,
    SkipStats::filteredDisjBatchScoreWindows,
    SkipStats::filteredConjBatchCountWindows,
    SkipStats::filteredCountCandidateAdmits,
    SkipStats::filteredCountCandidateDenseLatchBacks,
    SkipStats::ownedFilterMaterializations,
    SkipStats::ownedFilterServes,
    SkipStats::exactTermCountBatches,
  };
}

FilteredCountResult runUnfilteredCount(SearchEngine& engine,
                                       FilteredCountShape shape,
                                       std::string_view collection) {
  auto req = localReq(engine);
  req->collection(collection);
  auto& cur = req->topDocs("q").countLimit().limit(0);
  cur.rawQuery() = filteredCountBody(cur.mr(), shape);

  SkipStatsGuard statsGuard;
  {
    WholeMembershipPlanGuard wholeGuard(true);
    req->execute(false);
  }
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return {
    req->getMatchCount("q"),
    SkipStats::conjDenseCountWindows,
    SkipStats::conjDisjGroupCountWindows,
    SkipStats::conjCountFallbacks,
    SkipStats::countBulkFillCalls,
    SkipStats::docsOnlyWordProbeAdvances,
    SkipStats::tfreqBlocksDecoded,
    SkipStats::filteredDisjBatchEngagements,
    SkipStats::filteredDisjBatchPostingsFeedEngagements,
    SkipStats::filteredDisjBatchCountWindows,
    SkipStats::filteredDisjBatchScoreWindows,
    SkipStats::filteredConjBatchCountWindows,
    SkipStats::filteredCountCandidateAdmits,
    SkipStats::filteredCountCandidateDenseLatchBacks,
    SkipStats::ownedFilterMaterializations,
    SkipStats::ownedFilterServes,
    SkipStats::exactTermCountBatches,
  };
}

void indexFilteredCountDocs(CollectionHelper& helper, bool multiSegment) {
  constexpr int32_t segmentDocs = DocsEnumMeta::L1_DOCS + 193;
  int32_t segmentCount = multiSegment ? 2 : 1;
  for (int32_t segment = 0; segment < segmentCount; segment++) {
    std::vector<Doc> docs;
    docs.reserve(segmentDocs);
    for (int32_t local = 0; local < segmentDocs; local++) {
      int32_t doc = segment * segmentDocs + local;
      std::string body;
      if ((doc & 1) == 0) body += "alpha ";
      if ((doc % 3) != 0) body += "beta ";
      if ((doc % 5) != 0) body += "gamma ";
      body += (doc % 4) == 0 ? "quick fox" : "quick noise fox";

      std::string filter = (doc % 8) == 0 ? "other" : "fat";
      if ((doc % 8) != 0) {
        filter += " fat_term_single fat_intersection_single fat_union_single fat_phrase_single"
                  " fat_term_multi fat_intersection_multi fat_union_multi fat_phrase_multi";
      }
      if ((doc % 1021) == 0) {
        filter += " rare rare_term_single rare_intersection_single rare_union_single rare_phrase_single"
                  " rare_term_multi rare_intersection_multi rare_union_multi rare_phrase_multi";
      }
      docs.push_back(flatdoc(
          "id", "fc_" + std::to_string(doc),
          "body_w", body, "filter_w", filter));
    }
    auto result = helper.indexAll(docs, UpdateMessage::COMMIT);
    ASSERT_TRUE(result.success) << result.error_message;
  }
}

void expectFilteredCountEquivalence(SearchEngine& engine, bool multiSegment) {
  CollectionHelper helper;
  indexFilteredCountDocs(helper, multiSegment);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), multiSegment ? 2u : 1u);

  constexpr std::array<FilteredCountShape, 4> shapes = {
    FilteredCountShape::TERM,
    FilteredCountShape::INTERSECTION,
    FilteredCountShape::UNION,
    FilteredCountShape::PHRASE,
  };
  constexpr std::array<std::string_view, 4> fatSingle = {
    "fat_term_single", "fat_intersection_single", "fat_union_single", "fat_phrase_single"};
  constexpr std::array<std::string_view, 4> fatMulti = {
    "fat_term_multi", "fat_intersection_multi", "fat_union_multi", "fat_phrase_multi"};
  constexpr std::array<std::string_view, 4> rareSingle = {
    "rare_term_single", "rare_intersection_single", "rare_union_single", "rare_phrase_single"};
  constexpr std::array<std::string_view, 4> rareMulti = {
    "rare_term_multi", "rare_intersection_multi", "rare_union_multi", "rare_phrase_multi"};
  const auto& fatFilters = multiSegment ? fatMulti : fatSingle;
  const auto& rareFilters = multiSegment ? rareMulti : rareSingle;
  for (size_t shapeOrd = 0; shapeOrd < shapes.size(); shapeOrd++) {
    FilteredCountShape shape = shapes[shapeOrd];
    std::array<std::string_view, 2> filters{
        fatFilters[shapeOrd], rareFilters[shapeOrd]};
    int64_t fatCount = 0;
    for (size_t filterOrd = 0; filterOrd < filters.size(); filterOrd++) {
      std::string_view filter = filters[filterOrd];
      auto folded = runFilteredCount(
          engine, shape, filter, FilteredCountPath::FOLDED);
      auto plain = runFilteredCount(
          engine, shape, filter, FilteredCountPath::PLAIN_INTERSECTION);
      auto materialized = runFilteredCount(
          engine, shape, filter, FilteredCountPath::MATERIALIZED);
      SCOPED_TRACE(std::string(filteredCountShapeName(shape)) + "/"
                   + std::string(filter));
      EXPECT_GT(plain.count, 0);
      EXPECT_EQ(folded.count, plain.count);
      EXPECT_EQ(folded.count, materialized.count);

      if (filterOrd == 0) {
        fatCount = folded.count;
        if (shape == FilteredCountShape::PHRASE) {
          EXPECT_EQ(folded.denseWindows, 0);
          EXPECT_EQ(folded.disjGroupWindows, 0);
          EXPECT_EQ(folded.sparseFallbacks, 0);
        } else if (shape == FilteredCountShape::INTERSECTION) {
          EXPECT_GT(folded.exactTermCountBatches, 0);
          EXPECT_EQ(folded.denseWindows, 0);
          EXPECT_EQ(folded.disjGroupWindows, 0);
        } else {
          EXPECT_TRUE(folded.denseWindows > 0
                      || folded.disjGroupWindows > 0);
        }
        if (shape == FilteredCountShape::UNION) {
          EXPECT_GT(folded.disjGroupWindows, 0);
        }
      } else {
        EXPECT_LT(folded.count, fatCount);
        EXPECT_EQ(folded.denseWindows, 0);
        EXPECT_EQ(folded.disjGroupWindows, 0);
        EXPECT_EQ(folded.sparseFallbacks, 0);
        if (shape == FilteredCountShape::INTERSECTION) {
          EXPECT_GT(folded.exactTermCountBatches, 0);
        }
      }
    }
  }
}

void appendRepeatedTerm(std::string& body, std::string_view term, int32_t count) {
  for (int32_t i = 0; i < count; i++) {
    if (!body.empty()) body.push_back(' ');
    body.append(term);
  }
}

void addPrunableFacetDocs(CollectionHelper& helper, int32_t segmentCount) {
  const int32_t segmentDocs = 3 * Postings::DOCS_BLOCK_SIZE + 40;
  for (int32_t segment = 0; segment < segmentCount; segment++) {
    std::vector<Doc> docs;
    docs.reserve((size_t) segmentDocs);
    for (int32_t local = 0; local < segmentDocs; local++) {
      int32_t doc = segment * segmentDocs + local;
      std::string body = "common";
      if (doc < 6) {
        int32_t rareTf = 8 - doc;
        appendRepeatedTerm(body, "rare", rareTf);
        appendRepeatedTerm(body, "pad", 8 - rareTf);
        body += " medium";
      } else {
        if ((doc % 9) == 0) body += " medium";
        appendRepeatedTerm(body, "filler", 60);
      }
      docs.push_back(flatdoc(
          "id", "p" + std::to_string(doc),
          "body_w", body,
          "group_s", "g" + std::to_string(doc % 4)));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
}

void setPrunableDisjunction(OpCursor& cur) {
  cur.rawQuery() = qb::boolean(
      cur.mr(), /*required=*/{},
      /*optional=*/{qb::match(cur.mr(), "body_w", "common"),
                    qb::match(cur.mr(), "body_w", "medium"),
                    qb::match(cur.mr(), "body_w", "rare")});
}

void expectPrunedFacetTwoPassMatchesExhaustive(CollectionHelper& helper,
                                                int32_t segmentCount) {
  addPrunableFacetDocs(helper, segmentCount);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), (size_t) segmentCount);
  const int64_t topK = 3;

  auto baseline = localReq(helper.getSearchEngine());
  baseline->collection("main");
  auto& baselineRank = baseline->topDocs("rank").countLimit().getScores()
      .fields({"id"}).limit(topK);
  setPrunableDisjunction(baselineRank);
  auto& baselineDomain = baseline->topDocs("domain").countLimit().limit(0);
  setPrunableDisjunction(baselineDomain);
  baselineDomain.facet("groups", "group_s").limit(-1);
  baseline->execute(false);
  ASSERT_OK(baseline);

  auto actual = localReq(helper.getSearchEngine());
  actual->collection("main");
  auto& actualRank = actual->topDocs("rank").countLimit().getScores()
      .fields({"id"}).limit(topK);
  setPrunableDisjunction(actualRank);
  actualRank.facet("groups", "group_s").limit(-1);

  int64_t pruningEvents = 0;
  int64_t domainWindows = 0;
  {
    SkipStatsGuard stats;
    actual->execute(false);
    pruningEvents = SkipStats::maxScoreBufferCompactions
        + SkipStats::maxScoreDeadOuterJumps;
    domainWindows = SkipStats::bulkDomainWindowsFed;
  }
  ASSERT_OK(actual);

  EXPECT_EQ(resultIds(*baseline, "rank"), resultIds(*actual, "rank"));
  EXPECT_EQ(resultScoreMap(*baseline, "rank"), resultScoreMap(*actual, "rank"));
  EXPECT_EQ(resultFacetMap(*baseline, "domain", "groups"),
            resultFacetMap(*actual, "rank", "groups"));
  EXPECT_EQ(baseline->getMatchCount("rank"), actual->getMatchCount("rank"));
  EXPECT_EQ(baseline->getMatchCount("domain"), actual->getMatchCount("rank"));
  EXPECT_GT(actual->getMatchCount("rank"), topK);
  EXPECT_GT(domainWindows, 0);
  EXPECT_GT(pruningEvents, 0);
}

void indexSparseConstantDispatchDocs(CollectionHelper& helper) {
  // These tests assert collector-path counters; filter admission/materialization
  // is independent work that would otherwise contaminate those counters.
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  std::vector<Doc> docs;
  docs.reserve(1024);
  for (int32_t doc = 0; doc < 1024; doc++) {
    docs.push_back(flatdoc(
        "id", "sc_" + std::to_string(doc),
        "limit_s", doc < 32 ? "yes" : "no",
        "over_s", doc < 33 ? "yes" : "no",
        "all_s", "yes",
        "group_s", "g" + std::to_string(doc % 4)));
  }
  auto result = helper.indexAll(docs, UpdateMessage::COMMIT);
  ASSERT_TRUE(result.success) << result.error_message;
}

struct SparseConstantDispatchResult {
  std::vector<std::string> ids;
  std::map<std::string, int64_t> facets;
  int64_t found = 0;
  int64_t pullCollections = 0;
  int64_t domainWindows = 0;
  int64_t bulkFillCalls = 0;
};

SparseConstantDispatchResult runSparseConstantDispatch(
    SearchEngine& engine, std::string_view filterField,
    bool passive, bool secondFilter = false) {
  auto req = localReq(engine);
  req->collection("main");
  auto& topDocs = req->topDocs("q").allQuery().countLimit()
      .fields({"id"}).limit(10);
  if (!filterField.empty()) {
    topDocs.matchFilter(filterField, "yes");
  }
  if (secondFilter) {
    topDocs.matchFilter("all_s", "yes");
  }
  topDocs.facet("groups", "group_s").limit(-1);

  SparseConstantDispatchResult result;
  {
    SkipStatsGuard stats;
    TopDocsFilterFoldGuard fold(passive);
    req->execute(false);
    result.pullCollections = SkipStats::constantPullDomainCollections;
    result.domainWindows = SkipStats::bulkDomainWindowsFed;
    result.bulkFillCalls = SkipStats::countBulkFillCalls;
  }
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  result.ids = resultIds(*req, "q");
  result.facets = resultFacetMap(*req, "q", "groups");
  result.found = req->getMatchCount("q");
  return result;
}
}  // namespace

class SearchEngineTest : public LuxirTest {
public:
};

TEST_F(SearchEngineTest, prunedTopDocsFacetTwoPassMatchesExhaustive) {
  CollectionHelper helper;
  expectPrunedFacetTwoPassMatchesExhaustive(helper, 1);
}

TEST_F(SearchEngineTest, prunedTopDocsFacetTwoPassMatchesExhaustiveMultiSegment) {
  CollectionHelper helper;
  expectPrunedFacetTwoPassMatchesExhaustive(helper, 3);
}

TEST_F(SearchEngineTest, aggregateOpsEmptyIndexEmitNull) {
  CollectionHelper helper;

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->requestId("test_aggregate_ops_empty_index_emit_null");

  auto& topDocs = req->topDocs("q").allQuery().countLimit();
  topDocs.avg("nested_avg", "foo_i");
  topDocs.sum("nested_sum", "foo_i");

  req->avg("root_avg", "foo_i");
  req->sum("root_sum", "foo_i");
  req->min("root_min", "foo_i");
  req->max("root_max", "foo_i");

  req->execute();

  ASSERT_EQ(1u, req->responses.size()) << req->toString();
  const auto& response = req->responses[0]->proto;
  ASSERT_FALSE(hasError(response)) << req->toString();
  ASSERT_TRUE(response.ops.contains("root_avg")) << req->toString();
  EXPECT_TRUE(response.ops.at("root_avg")->isNull());
  EXPECT_TRUE(response.ops.at("root_sum")->isNull());
  EXPECT_TRUE(response.ops.at("root_min")->isNull());
  EXPECT_TRUE(response.ops.at("root_max")->isNull());

  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr);
  ASSERT_EQ(0, docs->found.value_or(0));
  ASSERT_TRUE(docs->ops.contains("nested_avg")) << req->toString();
  EXPECT_TRUE(docs->ops.at("nested_avg")->isNull());
  EXPECT_TRUE(docs->ops.at("nested_sum")->isNull());
}

// Root-level min/max across 2 segments over int, float, double, and
// multi-valued int fields.  Negative values matter: the sortable encodings
// must keep ordering across the sign, since min/max compare raw encoded bits.
TEST_F(SearchEngineTest, minMaxOps) {
  CollectionHelper helper;
  helper.clear();
  helper.index(flatdoc("foo_i", -8, "foo_f", -2.5, "foo_d", 3.5,
                       "prices_is", vec_i(20, 35, 45)), UpdateMessage::COMMIT);
  helper.index(flatdoc("foo_i", 23, "foo_f", 1.25, "foo_d", -1e100,
                       "prices_is", 3), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("foo_i", 5), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->topDocs("q").allQuery().countLimit();
  req->min("min_i", "foo_i");
  req->max("max_i", "foo_i");
  req->min("min_f", "foo_f");
  req->max("max_f", "foo_f");
  req->min("min_d", "foo_d");
  req->max("max_d", "foo_d");
  req->expr("min_is", "min(min(prices_is))");
  req->expr("max_is", "max(max(prices_is))");

  req->execute();

  ASSERT_EQ(1u, req->responses.size()) << req->toString();
  ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
  EXPECT_EQ(-8, req->scalar<int64_t>("min_i"));
  EXPECT_EQ(23, req->scalar<int64_t>("max_i"));
  EXPECT_EQ(-2.5, req->scalar<double>("min_f"));
  EXPECT_EQ(1.25, req->scalar<double>("max_f"));
  EXPECT_EQ(-1e100, req->scalar<double>("min_d"));
  EXPECT_EQ(3.5, req->scalar<double>("max_d"));
  EXPECT_EQ(3, req->scalar<int64_t>("min_is"));
  EXPECT_EQ(45, req->scalar<int64_t>("max_is"));
}

TEST_F(SearchEngineTest, sumOps) {
  CollectionHelper helper;
  helper.clear();
  constexpr int64_t twoTo53 = int64_t{1} << 53;
  helper.index(flatdoc("foo_i", twoTo53, "foo_f", 1.5,
                       "foo_d", 3.5, "prices_is", vec_i(20, 35, 45)),
               UpdateMessage::COMMIT);
  helper.index(flatdoc("foo_i", 1, "foo_f", -2.25,
                       "foo_d", -1.25, "prices_is", 3),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("foo_i", -twoTo53, "foo_f", 0.75),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& topDocs = req->topDocs("q").allQuery().countLimit();
  topDocs.sum("nested_i", "foo_i");
  req->sum("sum_i", "foo_i");
  req->sum("sum_f", "foo_f");
  req->sum("sum_d", "foo_d");
  req->expr("sum_is", "sum(avg(prices_is))");

  req->execute();

  ASSERT_OK(req);
  EXPECT_EQ(1, req->scalar<int64_t>("sum_i"));
  EXPECT_EQ(0.0, req->scalar<double>("sum_f"));
  EXPECT_EQ(2.25, req->scalar<double>("sum_d"));
  EXPECT_DOUBLE_EQ(109.0 / 3.0, req->scalar<double>("sum_is"));
  EXPECT_EQ(1, req->docList("q")->ops.at("nested_i")->asInt());
}

TEST_F(SearchEngineTest, dateAggregatesPreserveDatesAndRejectSum) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "a", "when_dt", int64_t{1000}),
               UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "b", "when_dt", int64_t{3000}),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  req->avg("average", "when_dt");
  req->min("minimum", "when_dt");
  req->max("maximum", "when_dt");

  req->execute();

  ASSERT_OK(req);
  EXPECT_DOUBLE_EQ(2000.0, req->scalar<double>("average"));
  EXPECT_EQ(1000, req->scalar<int64_t>("minimum"));
  EXPECT_EQ(3000, req->scalar<int64_t>("maximum"));

  auto invalid = localReq(luxirNode->getSearchEngine());
  invalid->collection("main");
  invalid->sum("bad", "when_dt");

  invalid->execute();

  ASSERT_FALSE(invalid->ok());
  EXPECT_NE(std::string::npos,
            invalid->errorMsg().find("cannot aggregate a DATE expression"));
}

// limit 0 ("count/aggregate only, no docs") must return an accurate count and any
// sub-op results without collecting, ranking, or constructing a top-K heap.
TEST_F(SearchEngineTest, limitZeroCountsWithoutDocs) {
  CollectionHelper helper;
  helper.index(flatdoc("foo_w", "brown cow", "foo_i", 17, "color_s", "red"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("foo_w", "charlie brown", "foo_i", 23, "color_s", "blue"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("foo_w", "brown", "foo_i", 5, "color_s", "brown"), UpdateMessage::COMMIT);

  // Score path: match query, limit 0 + count_limit.  Accurate count, zero docs.
  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs("q").matchQuery("foo_w", "brown").countLimit().limit(0);
    req->execute();

    ASSERT_OK(req);
    EXPECT_EQ(3, req->getMatchCount("q"));
    EXPECT_TRUE(req->getDocs("q").empty());
  }

  // A facet sub-op under a limit-0 topDocs still sees the full matching domain.
  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& q = req->topDocs("q").matchQuery("foo_w", "brown").countLimit().limit(0);
    q.facet("colors", "color_s").limit(-1);
    req->execute();

    ASSERT_OK(req);
    EXPECT_EQ(3, req->getMatchCount("q"));
    EXPECT_TRUE(req->getDocs("q").empty());

    const auto& docs = *req->docList("q");
    const auto& facet = std::get<luxir::api::FacetResult>(docs.ops.at("colors")->kind);
    int64_t facetTotal = 0;
    for (auto c : facet.counts) facetTotal += c;
    EXPECT_EQ(3, facetTotal);
  }

  // Field-sort path: sort by a column, limit 0 + count_limit.  Accurate count, zero docs.
  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& q = req->topDocs("q").matchQuery("foo_w", "brown").countLimit().limit(0);
    qb::sort(q, "foo_i", qb::ASC);
    req->execute();

    ASSERT_OK(req);
    EXPECT_EQ(3, req->getMatchCount("q"));
    EXPECT_TRUE(req->getDocs("q").empty());
  }
}

TEST_F(SearchEngineTest, wholeMembershipCachesPureCountQueryFamilies) {
  constexpr std::string_view collection = "whole_count_families";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  SchemaBuilder schema;
  auto& geo = schema.field("where");
  geo.type = api::FieldDef::FieldClass::GEO_POINT;
  geo.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 96; doc++) {
    std::string body;
    if ((doc % 2) == 0) body += "alpha ";
    if ((doc % 3) == 0) body += "beta ";
    if ((doc % 5) == 0) body += "gamma ";
    if ((doc % 7) == 0) body += "delta ";
    if ((doc % 11) == 0) body += "epsilon ";
    if ((doc % 3) == 0) {
      body += "quick fox ";
    } else if ((doc % 3) == 1) {
      body += "quick brown fox ";
    } else {
      body += "slow turtle ";
    }
    if ((doc % 4) != 3) {
      body += (doc % 4) == 0 ? "color "
          : (doc % 4) == 1 ? "colon " : "colors ";
    }
    if ((doc % 4) == 0) body += "presto ";
    if ((doc % 6) == 0) body += "prefix ";
    Doc indexed = flatdoc("id", "whole_" + std::to_string(doc),
                          "rank_i", (int64_t) doc,
                          "tag_s", (doc & 1) == 0 ? "alpha" : "zulu",
                          "where", std::vector<double>{
                              (double) doc - 48.0,
                              (double) (doc % 31) - 15.0});
    if ((doc % 13) != 0) {
      indexed.push_back({"body_w", body});
    }
    docs.push_back(std::move(indexed));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("whole_0", UpdateMessage::COMMIT).success);

  auto conjunction = [](std::pmr::memory_resource& mr,
                        std::string_view first,
                        std::string_view second) {
    return qb::boolean(
        mr, {qb::match(mr, "body_w", first),
             qb::match(mr, "body_w", second)});
  };
  std::vector<std::pair<std::string, WholeCountQueryBuilder>> families;
  families.emplace_back("term", [](auto& mr) {
    return qb::match(mr, "body_w", "alpha");
  });
  families.emplace_back("intersection", [=](auto& mr) {
    return conjunction(mr, "alpha", "beta");
  });
  families.emplace_back("required optional", [](auto& mr) {
    return qb::boolean(
        mr, {qb::match(mr, "body_w", "alpha")},
        {qb::match(mr, "body_w", "gamma")});
  });
  families.emplace_back("duplicate terms", [](auto& mr) {
    return qb::boolean(
        mr, {qb::boost(mr, qb::match(mr, "body_w", "alpha"), 1.0f),
             qb::boost(mr, qb::match(mr, "body_w", "alpha"), 1.0f)});
  });
  families.emplace_back("union", [](auto& mr) {
    return qb::boolean(
        mr, {}, {qb::match(mr, "body_w", "beta"),
                 qb::match(mr, "body_w", "gamma")}, {}, {}, 1);
  });
  families.emplace_back("phrase", [](auto& mr) {
    return qb::phraseWords(mr, "body_w", {"quick", "fox"});
  });
  families.emplace_back("sloppy phrase", [](auto& mr) {
    auto query = qb::phraseWords(mr, "body_w", {"quick", "fox"});
    std::get<api::PhraseQuery>(query.kind).slop = 2;
    return query;
  });
  families.emplace_back("negated boolean", [](auto& mr) {
    return qb::boolean(
        mr, {qb::all()}, {}, {qb::match(mr, "body_w", "gamma")});
  });
  families.emplace_back("filtered boolean", [](auto& mr) {
    return qb::boolean(
        mr, {qb::match(mr, "body_w", "alpha")}, {}, {},
        {qb::match(mr, "body_w", "epsilon")});
  });
  families.emplace_back("boosted", [=](auto& mr) {
    return qb::boost(mr, conjunction(mr, "alpha", "delta"), 3.0f);
  });
  families.emplace_back("constant score", [=](auto& mr) {
    return qb::constantScore(
        mr, conjunction(mr, "beta", "epsilon"), 4.0f);
  });
  families.emplace_back("rescore", [=](auto& mr) {
    return qb::rescore(
        mr, conjunction(mr, "gamma", "epsilon"), "add(score,1)");
  });
  families.emplace_back("prefix", [](auto& mr) {
    return qb::prefix(mr, "body_w", "pre");
  });
  families.emplace_back("wildcard", [](auto& mr) {
    return qb::wildcard(mr, "body_w", "col*");
  });
  families.emplace_back("regex", [](auto& mr) {
    return qb::regex(mr, "body_w", "col.*");
  });
  families.emplace_back("term range", [](auto& mr) {
    return qb::range(mr, "tag_s", qb::valStr(mr, "a"), nullptr,
                     qb::valStr(mr, "m"), nullptr);
  });
  families.emplace_back("fuzzy", [](auto& mr) {
    return qb::fuzzy(mr, "body_w", "color", 1, 0, 20);
  });
  families.emplace_back("exists", [](auto& mr) {
    return qb::exists(mr, "body_w");
  });
  families.emplace_back("numeric range", [](auto& mr) {
    return qb::range(mr, "rank_i", qb::valI64(mr, 10), nullptr,
                     qb::valI64(mr, 50), nullptr);
  });
  families.emplace_back("geo box", [](auto& mr) {
    return qb::geoBox(mr, "where", -5.0, 5.0, -20.0, 20.0);
  });
  families.emplace_back("geo distance", [](auto& mr) {
    return qb::geoDistance(mr, "where", 0.0, 0.0, 1000000.0);
  });

  for (const auto& [name, buildQuery] : families) {
    SCOPED_TRACE(name);
    WholeCountRun bypass = runWholeCount(
        helper.getSearchEngine(), collection, buildQuery);
    WholeCountRun build = runWholeCount(
        helper.getSearchEngine(), collection, buildQuery);
    WholeCountRun hit = runWholeCount(
        helper.getSearchEngine(), collection, buildQuery);
    EXPECT_EQ(bypass.found, build.found);
    EXPECT_EQ(build.found, hit.found);
    EXPECT_TRUE(bypass.docsEmpty);
    EXPECT_EQ(1, bypass.bypasses);
    EXPECT_EQ(1, bypass.fallbackSuppliers);
    EXPECT_EQ(1, bypass.contextsCreated);
    EXPECT_EQ(0, bypass.contextsOmitted);
    EXPECT_EQ(1, build.builds);
    EXPECT_EQ(0, build.fallbackSuppliers);
    EXPECT_EQ(1, build.contextsCreated);
    EXPECT_EQ(0, build.contextsOmitted);
    EXPECT_EQ(1, hit.hits);
    EXPECT_EQ(0, hit.fallbackSuppliers);
    EXPECT_EQ(1, hit.weightSkips);
    EXPECT_EQ(0, hit.contextsCreated);
    EXPECT_EQ(1, hit.contextsOmitted);

    if (name == "phrase") {
      auto req = localReq(helper.getSearchEngine());
      req->collection(collection);
      auto& topDocs = req->topDocs("q").countLimit().limit(0);
      auto phrase =
          qb::phraseWords(topDocs.mr(), "body_w", {"quick", "fox"});
      auto inner = qb::boost(
          topDocs.mr(), phrase, std::numeric_limits<float>::max());
      topDocs.rawQuery() = qb::boost(topDocs.mr(), inner, 2.0f);

      SkipStatsGuard stats;
      req->execute(false);
      EXPECT_FALSE(req->ok());
      EXPECT_NE(std::string::npos,
                req->errorMsg().find("query boost product must be finite"));
      EXPECT_EQ(0, SkipStats::cacheFirstMembershipWeightSkips);
    }
    if (name == "duplicate terms") {  // whose boosts add up to more than a float holds
      auto req = localReq(helper.getSearchEngine());
      req->collection(collection);
      auto& topDocs = req->topDocs("q").countLimit().limit(0);
      topDocs.rawQuery() = qb::boolean(
          topDocs.mr(),
          {qb::boost(topDocs.mr(),
                     qb::match(topDocs.mr(), "body_w", "alpha"),
                     std::numeric_limits<float>::max()),
           qb::boost(topDocs.mr(),
                     qb::match(topDocs.mr(), "body_w", "alpha"),
                     std::numeric_limits<float>::max())});

      SkipStatsGuard stats;
      req->execute(false);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
    }
  }

  WholeCountRun unboostedHit = runWholeCount(
      helper.getSearchEngine(), collection, [=](auto& mr) {
        return conjunction(mr, "alpha", "delta");
      });
  EXPECT_EQ(1, unboostedHit.hits);
  WholeCountRun unwrappedConstantHit = runWholeCount(
      helper.getSearchEngine(), collection, [=](auto& mr) {
        return conjunction(mr, "beta", "epsilon");
      });
  EXPECT_EQ(1, unwrappedConstantHit.hits);
}

TEST_F(SearchEngineTest,
       wholeCountFactsIncludeSmallSegmentsAndOmitWeightAndContext) {
  LuxirConfig nodeConfig;
  nodeConfig.queryCacheBytes = 0;
  LuxirNode enabledNode(nodeConfig);
  LuxirNode disabledNode(nodeConfig);
  constexpr std::string_view collection = "whole_count_tiny_segment";
  CollectionHelper enabled(enabledNode, collection);
  CollectionHelper disabled(disabledNode, collection);

  FilterCacheConfig enabledConfig{
    .minSegmentDocs = 5,
    .admissionThreshold = 2,
  };
  auto cache = std::make_shared<FilterCache>(enabledConfig);
  enabled.getIndexWriter()->snapshots.readers.filterCache = cache;
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{
        .maxBytes = 0,
        .minSegmentDocs = 5,
        .admissionThreshold = 2,
      });

  for (CollectionHelper* helper : {&enabled, &disabled}) {
    std::vector<Doc> large;
    for (int32_t doc = 0; doc < 8; doc++) {
      large.push_back(flatdoc(
          "id", "large_" + std::to_string(doc), "body_w",
          (doc & 1) == 0 ? "quick fox" : "quick turtle"));
    }
    ASSERT_TRUE(helper->indexAll(large, UpdateMessage::COMMIT).success);
    std::vector<Doc> tiny;
    for (int32_t doc = 0; doc < 2; doc++) {
      tiny.push_back(flatdoc(
          "id", "tiny_" + std::to_string(doc), "body_w",
          (doc & 1) == 0 ? "quick fox" : "quick turtle"));
    }
    ASSERT_TRUE(helper->indexAll(tiny, UpdateMessage::COMMIT).success);
  }

  auto reader = enabled.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  std::vector<int32_t> segmentSizes;
  for (const auto& segment : reader->segments()) {
    segmentSizes.push_back(segment.maxDoc());
  }
  std::sort(segmentSizes.begin(), segmentSizes.end());
  EXPECT_EQ((std::vector<int32_t>{2, 8}), segmentSizes);

  auto query = [](std::pmr::memory_resource& mr) {
    return qb::phraseWords(mr, "body_w", {"quick", "fox"});
  };
  WholeCountRun cacheDisabled = runWholeCount(
      disabled.getSearchEngine(), collection, query);
  WholeCountRun cold = runWholeCount(
      enabled.getSearchEngine(), collection, query);
  WholeCountRun build = runWholeCount(
      enabled.getSearchEngine(), collection, query);
  WholeCountRun hit = runWholeCount(
      enabled.getSearchEngine(), collection, query);

  EXPECT_EQ(5, cacheDisabled.found);
  EXPECT_EQ(cacheDisabled.found, cold.found);
  EXPECT_EQ(cold.found, build.found);
  EXPECT_EQ(build.found, hit.found);
  EXPECT_EQ(0, cacheDisabled.weightSkips);
  EXPECT_EQ(0, cold.weightSkips);
  EXPECT_EQ(0, build.weightSkips);
  EXPECT_EQ(1, hit.weightSkips);
  EXPECT_EQ(1, cacheDisabled.contextsCreated);
  EXPECT_EQ(1, cold.contextsCreated);
  EXPECT_EQ(1, build.contextsCreated);
  EXPECT_EQ(0, hit.contextsCreated);
  EXPECT_EQ(0, cacheDisabled.contextsOmitted);
  EXPECT_EQ(0, cold.contextsOmitted);
  EXPECT_EQ(0, build.contextsOmitted);
  EXPECT_EQ(1, hit.contextsOmitted);
  EXPECT_EQ(0, build.builds);
  EXPECT_EQ(2, hit.cardinalityCounts);
  EXPECT_EQ(0u, cache->counters().builds);
}

TEST_F(SearchEngineTest,
       logicalValidationPrecedesDisabledColdAndWarmCachePlanning) {
  enum class InvalidShape {
    UNUSED_MATCH_NONE_BOOST_OVERFLOW,
    NONFINITE_CONSTANT_SCORE,
  };
  enum class CacheState {
    DISABLED,
    COLD,
    WARM,
  };

  auto validQuery = [](std::pmr::memory_resource& mr, InvalidShape shape) {
    auto phrase = qb::phraseWords(mr, "body_w", {"quick", "fox"});
    if (shape == InvalidShape::UNUSED_MATCH_NONE_BOOST_OVERFLOW) {
      return qb::boolean(mr, {phrase});
    }
    return qb::constantScore(mr, phrase, 1.0f);
  };

  auto invalidQuery = [](std::pmr::memory_resource& mr, InvalidShape shape) {
    auto phrase = qb::phraseWords(mr, "body_w", {"quick", "fox"});
    if (shape == InvalidShape::UNUSED_MATCH_NONE_BOOST_OVERFLOW) {
      auto none = qb::phraseWords(mr, "body_w", {});
      auto hidden = qb::boost(
          mr,
          qb::constantScore(
              mr, none, std::numeric_limits<float>::max()),
          std::numeric_limits<float>::max());
      // This optional never affects membership and is dropped by every
      // unscored Weight. Full-tree validation still visits its score state.
      return qb::boolean(mr, {phrase}, {hidden});
    }
    return qb::constantScore(
        mr, phrase, std::numeric_limits<float>::infinity());
  };

  auto run = [&](InvalidShape shape, CacheState state) {
    LuxirConfig config;
    config.queryCacheBytes = 0;
    LuxirNode node(config);
    constexpr std::string_view collection = "logical_validation_cache_state";
    CollectionHelper helper(node, collection);
    FilterCacheConfig cacheConfig{
      .maxBytes = state == CacheState::DISABLED ? 0 : 64u << 20,
      .minSegmentDocs = 0,
    };
    auto cache = std::make_shared<FilterCache>(cacheConfig);
    helper.getIndexWriter()->snapshots.readers.filterCache = cache;
    EXPECT_TRUE(helper.indexAll(std::array{
        flatdoc("id", "1", "body_w", "quick fox"),
        flatdoc("id", "2", "body_w", "quick brown fox"),
        flatdoc("id", "3", "body_w", "quick fox again"),
        flatdoc("id", "4", "body_w", "slow turtle")},
        UpdateMessage::COMMIT).success);

    if (state == CacheState::WARM) {
      WholeCountRun bypass = runWholeCount(
          node.getSearchEngine(), collection,
          [&](auto& mr) { return validQuery(mr, shape); });
      WholeCountRun build = runWholeCount(
          node.getSearchEngine(), collection,
          [&](auto& mr) { return validQuery(mr, shape); });
      WholeCountRun hit = runWholeCount(
          node.getSearchEngine(), collection,
          [&](auto& mr) { return validQuery(mr, shape); });
      EXPECT_EQ(bypass.found, build.found);
      EXPECT_EQ(build.found, hit.found);
      EXPECT_EQ(1, hit.weightSkips);
    }

    auto before = cache->counters();
    auto request = localReq(node.getSearchEngine());
    request->collection(collection);
    auto& topDocs = request->topDocs("q").countLimit().limit(0);
    topDocs.rawQuery() = invalidQuery(topDocs.mr(), shape);
    SkipStatsGuard stats;
    request->execute(false);
    EXPECT_FALSE(request->ok());
    EXPECT_EQ(0, SkipStats::cacheFirstMembershipWeightSkips);
    auto after = cache->counters();
    EXPECT_EQ(before.hits, after.hits);
    EXPECT_EQ(before.misses, after.misses);
    EXPECT_EQ(before.admissions, after.admissions);
    EXPECT_EQ(before.buildAttempts, after.buildAttempts);
    EXPECT_EQ(before.builds, after.builds);
    EXPECT_EQ(before.readerStableHits, after.readerStableHits);
    return request->errorMsg();
  };

  for (InvalidShape shape : {
           InvalidShape::UNUSED_MATCH_NONE_BOOST_OVERFLOW,
           InvalidShape::NONFINITE_CONSTANT_SCORE}) {
    SCOPED_TRACE((int) shape);
    std::string disabled = run(shape, CacheState::DISABLED);
    std::string cold = run(shape, CacheState::COLD);
    std::string warm = run(shape, CacheState::WARM);
    EXPECT_EQ(disabled, cold);
    EXPECT_EQ(cold, warm);
    std::string_view expected =
        shape == InvalidShape::UNUSED_MATCH_NONE_BOOST_OVERFLOW
        ? "query boost product must be finite"
        : "constant score must be finite";
    EXPECT_NE(std::string::npos, disabled.find(expected));
  }
}

TEST_F(SearchEngineTest, limitZeroGetScoresUsesUnscoredWholeMembership) {
  constexpr std::string_view collection = "whole_count_get_scores";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  for (int32_t doc = 0; doc < 32; doc++) {
    ASSERT_TRUE(helper.index(
        flatdoc("id", "score_" + std::to_string(doc), "body_w",
                doc % 2 == 0 ? "alpha beta" : "alpha"),
        doc == 31 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("score_0", UpdateMessage::COMMIT).success);

  WholeCountQueryBuilder query = [](auto& mr) {
    return qb::boolean(
        mr, {qb::match(mr, "body_w", "alpha"),
             qb::match(mr, "body_w", "beta")});
  };
  WholeCountRun bypass = runWholeCount(
      helper.getSearchEngine(), collection, query, true);
  WholeCountRun build = runWholeCount(
      helper.getSearchEngine(), collection, query, true);
  WholeCountRun hit = runWholeCount(
      helper.getSearchEngine(), collection, query, true);
  EXPECT_EQ(15, bypass.found);
  EXPECT_EQ(bypass.found, build.found);
  EXPECT_EQ(build.found, hit.found);
  EXPECT_EQ(1, bypass.bypasses);
  EXPECT_EQ(1, build.builds);
  EXPECT_EQ(1, hit.hits);
  EXPECT_FALSE(bypass.hasScoreValues);
  EXPECT_FALSE(build.hasScoreValues);
  EXPECT_FALSE(hit.hasScoreValues);
}

TEST_F(SearchEngineTest, wholeCountConstantGateAvoidsWholeAdmission) {
  constexpr std::string_view collection = "whole_count_constants";
  CollectionHelper helper(collection);
  auto cache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 32; doc++) {
    docs.push_back(flatdoc(
        "id", "constant_" + std::to_string(doc), "body_w",
        doc % 2 == 0 ? "alpha" : "beta"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  WholeCountQueryBuilder all = [](auto& mr) {
    unused(mr);
    return qb::all();
  };
  WholeCountQueryBuilder term = [](auto& mr) {
    return qb::match(mr, "body_w", "alpha");
  };
  WholeCountQueryBuilder singletonBoolean = [](auto& mr) {
    return qb::boolean(mr, {qb::match(mr, "body_w", "alpha")});
  };
  WholeCountQueryBuilder none = [](auto& mr) {
    return qb::phraseWords(mr, "body_w", {});
  };
  for (int round = 0; round < 3; round++) {
    WholeCountRun allRun = runWholeCount(
        helper.getSearchEngine(), collection, all);
    WholeCountRun noneRun = runWholeCount(
        helper.getSearchEngine(), collection, none);
    WholeCountRun termRun = runWholeCount(
        helper.getSearchEngine(), collection, term);
    WholeCountRun singletonBooleanRun = runWholeCount(
        helper.getSearchEngine(), collection, singletonBoolean);
    EXPECT_EQ(32, allRun.found);
    EXPECT_EQ(0, noneRun.found);
    EXPECT_EQ(16, termRun.found);
    EXPECT_EQ(16, singletonBooleanRun.found);
    EXPECT_EQ(0, allRun.hits + allRun.builds + allRun.bypasses);
    EXPECT_EQ(1, noneRun.constants);
    EXPECT_EQ(0, noneRun.hits + noneRun.builds + noneRun.bypasses);
    EXPECT_EQ(1, termRun.constants);
    EXPECT_EQ(0, termRun.hits + termRun.builds + termRun.bypasses);
    EXPECT_EQ(1, singletonBooleanRun.constants);
    EXPECT_EQ(0, singletonBooleanRun.hits + singletonBooleanRun.builds
                     + singletonBooleanRun.bypasses);
    EXPECT_EQ(0, allRun.weightSkips + noneRun.weightSkips
                     + termRun.weightSkips
                     + singletonBooleanRun.weightSkips);
  }
  EXPECT_EQ(0u, cache->entryCountForTest());
  EXPECT_EQ(0u, cache->counters().buildAttempts);
}

TEST_F(SearchEngineTest, foldedNamedFilterUsesWholeCompoundPlan) {
  constexpr std::string_view collection = "whole_count_folded_filter";
  CollectionHelper helper(collection);
  auto cache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 24; doc++) {
    docs.push_back(flatdoc(
        "id", "folded_" + std::to_string(doc), "body_w", "browse",
        "keep_s", doc % 2 == 0 ? "yes" : "no"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("folded_0", UpdateMessage::COMMIT).success);

  auto run = [&]() {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    req->topDocs("q").allQuery().countLimit().limit(0)
        .matchFilter("keep_s", "yes");
    SkipStatsGuard stats;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return WholeCountRun{
      req->getMatchCount("q"),
      SkipStats::wholeCountHits,
      SkipStats::wholeCountBuilds,
      SkipStats::wholeCountBypasses,
      SkipStats::wholeCountConstant,
      SkipStats::wholeCountFallbackSuppliers,
      req->getDocs("q").empty(),
      false,
    };
  };

  WholeCountRun bypass = run();
  WholeCountRun build = run();
  WholeCountRun hit = run();
  EXPECT_EQ(11, bypass.found);
  EXPECT_EQ(bypass.found, build.found);
  EXPECT_EQ(build.found, hit.found);
  EXPECT_EQ(1, bypass.bypasses);
  EXPECT_EQ(1, bypass.fallbackSuppliers);
  EXPECT_EQ(1, build.builds);
  EXPECT_EQ(1, hit.hits);
  EXPECT_EQ(0, hit.fallbackSuppliers);
  // The whole Boolean and its separable filter clause intentionally retain
  // distinct membership keys in Stage 2.
  EXPECT_EQ(2u, cache->entryCountForTest());

  auto passive = localReq(helper.getSearchEngine());
  passive->collection(collection);
  passive->topDocs("q").allQuery().countLimit().limit(0)
      .matchFilter("keep_s", "yes");
  {
    TopDocsFilterFoldGuard fold(true);
    SkipStatsGuard stats;
    passive->execute(false);
    EXPECT_EQ(0, SkipStats::wholeCountHits + SkipStats::wholeCountBuilds
                     + SkipStats::wholeCountBypasses
                     + SkipStats::wholeCountConstant);
  }
  ASSERT_OK(passive);
  EXPECT_EQ(11, passive->getMatchCount("q"));
}

TEST_F(SearchEngineTest, wholeCountGatesSegmentsAndComposesDeletesOnce) {
  constexpr std::string_view collection = "whole_count_segment_gate";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});

  std::vector<Doc> firstSegment;
  std::vector<std::string> firstIds;
  for (int32_t doc = 0; doc < 8; doc++) {
    std::string id = "old_" + std::to_string(doc);
    firstIds.push_back(id);
    firstSegment.push_back(flatdoc(
        "id", id, "body_w", doc % 2 == 0 ? "alpha" : "beta"));
  }
  ASSERT_TRUE(helper.indexAll(
      firstSegment, UpdateMessage::COMMIT).success);
  std::vector<Doc> secondSegment;
  for (int32_t doc = 0; doc < 8; doc++) {
    secondSegment.push_back(flatdoc(
        "id", "new_" + std::to_string(doc), "body_w",
        doc % 2 == 0 ? "alpha" : "beta"));
  }
  ASSERT_TRUE(helper.indexAll(
      secondSegment, UpdateMessage::COMMIT).success);
  firstIds.pop_back();
  ASSERT_TRUE(helper.deleteByIds(
      firstIds, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());

  WholeCountQueryBuilder term = [](auto& mr) {
    return qb::match(mr, "body_w", "alpha");
  };
  WholeCountRun bypass = runWholeCount(
      helper.getSearchEngine(), collection, term);
  WholeCountRun build = runWholeCount(
      helper.getSearchEngine(), collection, term);
  WholeCountRun hit = runWholeCount(
      helper.getSearchEngine(), collection, term);
  EXPECT_EQ(4, bypass.found);
  EXPECT_EQ(bypass.found, build.found);
  EXPECT_EQ(build.found, hit.found);
  EXPECT_EQ(1, bypass.constants);
  EXPECT_EQ(1, bypass.bypasses);
  EXPECT_EQ(1, bypass.fallbackSuppliers);
  EXPECT_EQ(1, build.constants);
  EXPECT_EQ(1, build.builds);
  EXPECT_EQ(1, hit.constants);
  EXPECT_EQ(1, hit.hits);

  WholeCountQueryBuilder empty = [](auto& mr) {
    return qb::phraseWords(mr, "body_w", {"alpha", "beta"});
  };
  WholeCountRun emptyBypass = runWholeCount(
      helper.getSearchEngine(), collection, empty);
  WholeCountRun emptyBuild = runWholeCount(
      helper.getSearchEngine(), collection, empty);
  WholeCountRun emptyHit = runWholeCount(
      helper.getSearchEngine(), collection, empty);
  EXPECT_EQ(0, emptyBypass.found);
  EXPECT_EQ(0, emptyBuild.found);
  EXPECT_EQ(0, emptyHit.found);
  EXPECT_EQ(2, emptyBypass.bypasses);
  EXPECT_EQ(1, emptyBuild.builds);
  EXPECT_EQ(1, emptyHit.hits);
}

TEST_F(SearchEngineTest, wholeCountKeepsCacheOffInertAndCachesCanonicalPreparedSources) {
  constexpr std::string_view cacheOffCollection = "whole_count_cache_off";
  CollectionHelper cacheOff(cacheOffCollection);
  auto disabled = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});
  cacheOff.getIndexWriter()->snapshots.readers.filterCache = disabled;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 24; doc++) {
    docs.push_back(flatdoc(
        "id", "off_" + std::to_string(doc), "body_w",
        doc % 3 == 0 ? "alpha beta" : "alpha"));
  }
  ASSERT_TRUE(cacheOff.indexAll(docs, UpdateMessage::COMMIT).success);
  WholeCountQueryBuilder query = [](auto& mr) {
    return qb::boolean(
        mr, {qb::match(mr, "body_w", "alpha"),
             qb::match(mr, "body_w", "beta")});
  };
  for (int round = 0; round < 3; round++) {
    WholeCountRun run = runWholeCount(
        cacheOff.getSearchEngine(), cacheOffCollection, query);
    EXPECT_EQ(8, run.found);
    EXPECT_EQ(0, run.hits + run.builds + run.bypasses + run.constants
                     + run.fallbackSuppliers);
  }
  EXPECT_EQ(0u, disabled->entryCountForTest());
  EXPECT_EQ(0u, disabled->counters().buildAttempts);

  constexpr std::string_view preparedCollection = "whole_count_prepared";
  CollectionHelper prepared(preparedCollection);
  auto preparedCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  prepared.getIndexWriter()->snapshots.readers.filterCache = preparedCache;
  ASSERT_TRUE(prepared.indexAll(docs, UpdateMessage::COMMIT).success);
  WholeCountRun bypass = runWholeCount(
      prepared.getSearchEngine(), preparedCollection, query, false, true);
  WholeCountRun build = runWholeCount(
      prepared.getSearchEngine(), preparedCollection, query, false, true);
  WholeCountRun hit = runWholeCount(
      prepared.getSearchEngine(), preparedCollection, query, false, true);
  EXPECT_EQ(8, bypass.found);
  EXPECT_EQ(8, build.found);
  EXPECT_EQ(8, hit.found);
  EXPECT_EQ(1, bypass.bypasses);
  EXPECT_EQ(1, bypass.fallbackSuppliers);
  EXPECT_EQ(1, build.builds);
  EXPECT_EQ(1, hit.hits);
  EXPECT_EQ(1u, preparedCache->entryCountForTest());
}

TEST_F(SearchEngineTest, fuzzyWholeCountSeparatesCoreGenerations) {
  constexpr std::string_view collection = "whole_count_fuzzy_core";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  ASSERT_TRUE(helper.indexAll(
      {flatdoc("id", "f0", "body_w", "color"),
       flatdoc("id", "f1", "body_w", "colon"),
       flatdoc("id", "f2", "body_w", "other")},
      UpdateMessage::COMMIT).success);
  WholeCountQueryBuilder fuzzy = [](auto& mr) {
    return qb::fuzzy(mr, "body_w", "color", 1, 0, 20);
  };
  WholeCountRun oldBypass = runWholeCount(
      helper.getSearchEngine(), collection, fuzzy);
  WholeCountRun oldBuild = runWholeCount(
      helper.getSearchEngine(), collection, fuzzy);
  WholeCountRun oldHit = runWholeCount(
      helper.getSearchEngine(), collection, fuzzy);
  EXPECT_EQ(2, oldBypass.found);
  EXPECT_EQ(1, oldBypass.bypasses);
  EXPECT_EQ(0, oldBuild.builds);
  EXPECT_EQ(1, oldHit.cardinalityCounts);

  ASSERT_TRUE(helper.indexAll(
      {flatdoc("id", "f3", "body_w", "colors"),
       flatdoc("id", "f4", "body_w", "other")},
      UpdateMessage::COMMIT).success);
  size_t segmentCount =
      helper.getIndexWriter()->snapshots.readers.getReader()->segments().size();
  ASSERT_GT(segmentCount, 1u);
  WholeCountRun newBypass = runWholeCount(
      helper.getSearchEngine(), collection, fuzzy);
  WholeCountRun newBuild = runWholeCount(
      helper.getSearchEngine(), collection, fuzzy);
  WholeCountRun newHit = runWholeCount(
      helper.getSearchEngine(), collection, fuzzy);
  EXPECT_EQ(3, newBypass.found);
  // The old core re-admits under the new expansion generation. The new
  // segment has a single live expansion clause, so the rewritten
  // disjunction's count is a constant df there and never touches the cache.
  EXPECT_EQ(1, newBypass.bypasses);
  EXPECT_EQ(0, newBuild.builds);
  EXPECT_EQ(0, newHit.hits);
  EXPECT_EQ(2, newHit.cardinalityCounts);
  EXPECT_EQ(1, newBypass.constants);
  EXPECT_EQ(1, newBuild.constants);
  EXPECT_EQ(0, newHit.constants);
}

TEST_F(SearchEngineTest, wholeCountBackoffBypassFallsBackOnce) {
  constexpr std::string_view collection = "whole_count_backoff";
  CollectionHelper helper(collection);
  FilterCacheConfig config{
      .minSegmentDocs = 0,
      .admissionThreshold = 1,
      .maxMetadataBytes = 64 * 1024,
  };
  auto cache = std::make_shared<FilterCache>(config);
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 32; doc++) {
    docs.push_back(flatdoc(
        "id", "backoff_" + std::to_string(doc), "body_w",
        doc % 4 == 0 ? "alpha beta" : "alpha"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  TermQuery alpha("body_w", "alpha");
  TermQuery beta("body_w", "beta");
  std::array<Query*, 2> required{&alpha, &beta};
  BooleanQuery query(required, {}, {}, {});
  publishWholeMembershipForTests(*reader, query);
  evictFilterValues(*cache);
  ASSERT_EQ(1u, cache->counters().unrepaidEvictions);

  uint64_t thrashSkips = cache->counters().populationDeferred;
  WholeCountRun fallback = runWholeCount(
      helper.getSearchEngine(), collection, [](auto& mr) {
        return qb::boolean(
            mr, {qb::match(mr, "body_w", "alpha"),
                 qb::match(mr, "body_w", "beta")});
      });
  EXPECT_EQ(8, fallback.found);
  EXPECT_EQ(0, fallback.bypasses);
  EXPECT_EQ(0, fallback.fallbackSuppliers);
  EXPECT_EQ(1, fallback.cardinalityCounts);
  EXPECT_EQ(0, fallback.builds + fallback.hits);
  EXPECT_EQ(thrashSkips, cache->counters().populationDeferred);
}

TEST_F(SearchEngineTest, wholeTopKCountFamiliesMatchCacheOffAtAllDepths) {
  constexpr std::string_view enabledCollection = "whole_topk_count_matrix";
  constexpr std::string_view disabledCollection =
      "whole_topk_count_matrix_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  auto cache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  enabled.getIndexWriter()->snapshots.readers.filterCache = cache;
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});

  struct Case {
    WholeTopKFamily family;
    int64_t limit;
    bool constant;
    std::string key;
  };
  std::vector<Case> cases;
  for (WholeTopKFamily family :
       {WholeTopKFamily::TERM, WholeTopKFamily::INTERSECTION,
        WholeTopKFamily::UNION, WholeTopKFamily::PHRASE,
        WholeTopKFamily::BOOSTED}) {
    for (int64_t limit : {10, 100, 1000}) {
      for (bool constant : {false, true}) {
        cases.push_back({
          family, limit, constant,
          "s3" + std::to_string(cases.size()) + "x"
        });
      }
    }
  }

  std::vector<Doc> docs;
  std::vector<std::string> deleted;
  for (int32_t doc = 0; doc < 1100; doc++) {
    std::string body = "filler";
    for (const Case& testCase : cases) {
      std::string a = testCase.key + "a";
      std::string b = testCase.key + "b";
      auto append = [&](const std::string& token) {
        body += " ";
        body += token;
      };
      switch (testCase.family) {
        case WholeTopKFamily::TERM:
        case WholeTopKFamily::BOOSTED:
          if ((doc & 1) == 0) append(a);
          break;
        case WholeTopKFamily::INTERSECTION:
          if ((doc & 1) == 0) append(a);
          if ((doc % 3) == 0) append(b);
          break;
        case WholeTopKFamily::UNION:
          if ((doc & 1) == 0) append(a);
          if ((doc % 5) == 0) append(b);
          break;
        case WholeTopKFamily::PHRASE:
          if ((doc % 4) == 0) {
            append(a);
            append(b);
          } else if ((doc % 7) == 0) {
            append(a);
            append("gap");
            append(b);
          }
          break;
      }
    }
    std::string id = "matrix_" + std::to_string(doc);
    docs.push_back(flatdoc("id", id, "body_w", body));
    if ((doc % 97) == 0) deleted.push_back(id);
  }
  ASSERT_TRUE(enabled.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(disabled.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(enabled.deleteByIds(deleted, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(disabled.deleteByIds(deleted, UpdateMessage::COMMIT).success);

  for (const Case& testCase : cases) {
    SCOPED_TRACE(testCase.key);
    WholeTopKRun offA = runWholeTopK(
        disabled.getSearchEngine(), disabledCollection,
        testCase.family, testCase.key, testCase.limit,
        testCase.constant);
    WholeTopKRun offB = runWholeTopK(
        disabled.getSearchEngine(), disabledCollection,
        testCase.family, testCase.key, testCase.limit,
        testCase.constant);
    expectSameWholeTopK(offA, offB);
    EXPECT_EQ(0, offA.hits + offA.builds + offA.bypasses
                     + offA.constants + offA.fallbackSuppliers);
    EXPECT_EQ(1, offA.contextsCreated);
    EXPECT_EQ(0, offA.contextsOmitted);

    WholeTopKRun bypass = runWholeTopK(
        enabled.getSearchEngine(), enabledCollection,
        testCase.family, testCase.key, testCase.limit,
        testCase.constant);
    WholeTopKRun build = runWholeTopK(
        enabled.getSearchEngine(), enabledCollection,
        testCase.family, testCase.key, testCase.limit,
        testCase.constant);
    WholeTopKRun hit = runWholeTopK(
        enabled.getSearchEngine(), enabledCollection,
        testCase.family, testCase.key, testCase.limit,
        testCase.constant);
    expectSameWholeTopK(offA, bypass);
    expectSameWholeTopK(offA, build);
    expectSameWholeTopK(offA, hit);
    EXPECT_EQ(1, bypass.bypasses);
    EXPECT_EQ(0, bypass.localCounts + offA.localCounts);
    EXPECT_EQ(1, bypass.fallbackSuppliers);
    EXPECT_EQ(1, bypass.contextsCreated);
    EXPECT_EQ(0, bypass.contextsOmitted);
    EXPECT_EQ(1, build.builds);
    EXPECT_EQ(1, build.contextsCreated);
    EXPECT_EQ(0, build.contextsOmitted);
    EXPECT_EQ(1, hit.hits);
    EXPECT_EQ(0, build.fallbackSuppliers);
    EXPECT_EQ(0, hit.fallbackSuppliers);
    EXPECT_EQ(1, hit.cacheFirstCountWeightSkips);
    EXPECT_EQ((int64_t)testCase.constant,
              hit.cacheFirstConstantWeightSkips);
    EXPECT_EQ((int64_t)!testCase.constant,
              hit.cacheFirstRankingWeights);
    EXPECT_EQ((int64_t)!testCase.constant, hit.contextsCreated);
    EXPECT_EQ((int64_t)testCase.constant, hit.contextsOmitted);
  }
  EXPECT_EQ(cases.size(), cache->entryCountForTest());
}

TEST_F(SearchEngineTest, wholeTopKCountConstantGateAndLimitOnlyStayCacheFree) {
  constexpr std::string_view collection = "whole_topk_count_o1";
  CollectionHelper helper(collection);
  auto cache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 64; doc++) {
    docs.push_back(flatdoc(
        "id", "o1_" + std::to_string(doc), "body_w",
        (doc & 1) == 0 ? "s3o1a" : "other",
        "group_s", (doc % 3) == 0 ? "a" : "b"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  WholeTopKRun exact = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::TERM,
      "s3o1", 10);
  EXPECT_EQ(32, exact.found);
  EXPECT_EQ(1, exact.constants);
  EXPECT_EQ(0, exact.hits + exact.builds + exact.bypasses);
  EXPECT_EQ(0u, cache->entryCountForTest());

  WholeTopKRun limitOnly = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::TERM,
      "s3o1", 10, false, false);
  EXPECT_EQ(exact.ids, limitOnly.ids);
  expectSameScoreMap(exact.scores, limitOnly.scores);
  EXPECT_EQ(0, limitOnly.hits + limitOnly.builds + limitOnly.bypasses
                   + limitOnly.constants + limitOnly.fallbackSuppliers);
  EXPECT_EQ(0u, cache->entryCountForTest());

  auto domainReq = localReq(helper.getSearchEngine());
  domainReq->collection(collection);
  auto& domainTopK = domainReq->topDocs("q").matchQuery(
      "body_w", "s3o1a").countLimit().getScores().fields({"id"}).limit(10);
  domainTopK.facet("groups", "group_s").limit(-1);
  {
    SkipStatsGuard stats;
    domainReq->execute(false);
    EXPECT_EQ(0, SkipStats::wholeTopKCountHits
                     + SkipStats::wholeTopKCountBuilds
                     + SkipStats::wholeTopKCountBypasses
                     + SkipStats::wholeTopKCountConstant);
  }
  ASSERT_OK(domainReq);

  auto sortedReq = localReq(helper.getSearchEngine());
  sortedReq->collection(collection);
  auto& sortedTopK = sortedReq->topDocs("q").matchQuery(
      "body_w", "s3o1a").countLimit().fields({"id"}).limit(10);
  qb::sort(sortedTopK, "id", qb::ASC);
  {
    SkipStatsGuard stats;
    sortedReq->execute(false);
    EXPECT_EQ(0, SkipStats::wholeTopKCountHits
                     + SkipStats::wholeTopKCountBuilds
                     + SkipStats::wholeTopKCountBypasses
                     + SkipStats::wholeTopKCountConstant);
  }
  ASSERT_OK(sortedReq);
}

TEST_F(SearchEngineTest,
       residentExactDomainOmitsRootWeightsAcrossExactConsumers) {
  constexpr std::string_view enabledCollection =
      "resident_exact_domain_consumers";
  constexpr std::string_view disabledCollection =
      "resident_exact_domain_consumers_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  enabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});

  struct Case {
    std::string_view key;
    int64_t limit;
    bool constant;
    bool getNumber;
    bool facet;
    bool stats;
  };
  constexpr std::array cases{
    Case{"s4facet", 0, false, true, true, false},
    Case{"s4stats", 0, false, true, false, true},
    Case{"s4constcount", 7, true, true, true, false},
    Case{"s4constdomain", 7, true, false, true, false},
  };

  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 96; doc++) {
    std::string body = "filler";
    for (size_t i = 0; i < cases.size(); i++) {
      if (doc % (int32_t)(i + 2) == 0) {
        body += " " + std::string(cases[i].key) + "a "
            + std::string(cases[i].key) + "b";
      }
    }
    docs.push_back(flatdoc(
        "id", "resident_" + std::to_string(doc),
        "body_w", body,
        "filter_w", doc % 5 == 0 ? "other" : "selected",
        "group_s", doc % 2 == 0 ? "even" : "odd",
        "value_i", doc));
  }
  ASSERT_TRUE(enabled.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(disabled.indexAll(docs, UpdateMessage::COMMIT).success);

  for (const Case& testCase : cases) {
    SCOPED_TRACE(testCase.key);
    auto off = runResidentExactDomain(
        disabled.getSearchEngine(), disabledCollection,
        testCase.key, testCase.limit, testCase.constant,
        testCase.getNumber, testCase.facet, testCase.stats);
    auto cold = runResidentExactDomain(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, testCase.limit, testCase.constant,
        testCase.getNumber, testCase.facet, testCase.stats);
    auto build = runResidentExactDomain(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, testCase.limit, testCase.constant,
        testCase.getNumber, testCase.facet, testCase.stats);
    auto hit = runResidentExactDomain(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, testCase.limit, testCase.constant,
        testCase.getNumber, testCase.facet, testCase.stats);

    expectSameResidentExactDomain(off, cold);
    expectSameResidentExactDomain(off, build);
    expectSameResidentExactDomain(off, hit);
    EXPECT_EQ(0, off.exactWeightSkips + off.constantWeightSkips);
    EXPECT_EQ(1, off.contextsCreated);
    EXPECT_EQ(0, off.contextsOmitted);
    EXPECT_GT(cold.streamFallbacks, 0);
    EXPECT_EQ(1, cold.contextsCreated);
    EXPECT_EQ(0, cold.contextsOmitted);
    EXPECT_GT(build.docSetCollections, 0);
    EXPECT_EQ(1, build.contextsCreated);
    EXPECT_EQ(0, build.contextsOmitted);
    EXPECT_EQ(1, hit.exactWeightSkips);
    EXPECT_GT(hit.docSetCollections, 0);
    EXPECT_EQ((int64_t)(testCase.constant && testCase.limit > 0),
              hit.constantWeightSkips);
    EXPECT_EQ(0, hit.contextsCreated);
    EXPECT_EQ(1, hit.contextsOmitted);
  }
}

TEST_F(SearchEngineTest, wholeTopKCountHandlesEmptyAndNonemptySegments) {
  constexpr std::string_view collection = "whole_topk_count_segments";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  std::vector<Doc> first;
  std::vector<Doc> second;
  for (int32_t doc = 0; doc < 24; doc++) {
    first.push_back(flatdoc(
        "id", "first_" + std::to_string(doc), "body_w",
        (doc & 1) == 0 ? "s3sega s3segb" : "s3sega"));
    second.push_back(flatdoc(
        "id", "second_" + std::to_string(doc), "body_w", "other"));
  }
  ASSERT_TRUE(helper.indexAll(first, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(second, UpdateMessage::COMMIT).success);
  ASSERT_EQ(2u,
            helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  WholeTopKRun bypass = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::INTERSECTION,
      "s3seg", 10);
  WholeTopKRun build = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::INTERSECTION,
      "s3seg", 10);
  WholeTopKRun hit = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::INTERSECTION,
      "s3seg", 10);
  EXPECT_EQ(12, hit.found);
  expectSameWholeTopK(bypass, build);
  expectSameWholeTopK(build, hit);
  EXPECT_EQ(2, bypass.bypasses);
  EXPECT_EQ(0, build.builds);
  EXPECT_EQ(1, build.localCounts);
  EXPECT_EQ(0, hit.hits);
  EXPECT_EQ(2, hit.cardinalityCounts);
  EXPECT_EQ(1, bypass.constants);
  EXPECT_EQ(1, build.constants);
  EXPECT_EQ(0, hit.constants);
}

TEST_F(SearchEngineTest, priorCardinalityKeepsCountsAndScoreBitsAtEveryRankingDepth) {
  constexpr std::string_view collection = "whole_cardinality";
  CollectionHelper helper(collection);
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .minSegmentDocs = 0, .maxMetadataBytes = 64 * 1024});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int doc = 0; doc < 256; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w",
        doc % 3 ? "carda" : doc % 2 ? "carda cardb" : "carda cardb cardb"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (bool constant : {false, true}) for (int64_t depth : {0, 10, 1000}) {
    SCOPED_TRACE(::testing::Message() << constant << '/' << depth);
    auto count = [&]() {
      return runWholeCount(helper.getSearchEngine(), collection, [&](auto& mr) {
        return wholeTopKQuery(mr, WholeTopKFamily::INTERSECTION, "card", constant);
      });
    };
    auto ranked = [&]() {
      return runWholeTopK(helper.getSearchEngine(), collection, WholeTopKFamily::INTERSECTION, "card", depth, constant);
    };
    cache->resize(0);
    auto offCount = count();
    auto offRanked = depth ? ranked() : WholeTopKRun{};
    cache->resize(1024 * 1024); cache->resetAdmission();
    auto wire = localReq(helper.getSearchEngine());
    seedWholeMembership(helper, wholeTopKQuery(wire->mr,
        WholeTopKFamily::INTERSECTION, "card", constant));
    evictFilterValues(*cache);
    auto before = cache->counters();
    if (depth) {
      auto result = ranked();
      expectSameWholeTopK(offRanked, result);
      expectBitIdenticalScoreMap(offRanked.scores, result.scores);
      EXPECT_EQ(1, result.cardinalityCounts);
      EXPECT_EQ(constant ? 1 : 0, result.bypasses);
      EXPECT_EQ(0, result.localCounts + result.fallbackSuppliers + result.hits + result.builds);
    } else {
      auto result = count();
      EXPECT_EQ(offCount.found, result.found);
      EXPECT_EQ(1, result.cardinalityCounts);
      EXPECT_EQ(0, result.bypasses);
      EXPECT_EQ(0, result.fallbackSuppliers + result.hits + result.builds);
    }
    auto after = cache->counters();
    EXPECT_EQ(before.builds, after.builds);
    EXPECT_EQ(before.hits, after.hits);
    EXPECT_EQ(before.assumedCredits, after.assumedCredits);
    EXPECT_EQ(before.assumedCharges + (constant && depth > 0 ? 1 : 0), after.assumedCharges);
    EXPECT_EQ(before.outstandingDebtNanos, after.outstandingDebtNanos);
    EXPECT_EQ(0u, after.residentBytes);
  }
}

TEST_F(SearchEngineTest, localWholeMembershipCombinesHitsBypassAndAnEmptySegment) {
  CollectionHelper helper("local_whole_segments");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .minSegmentDocs = 0, .admissionThreshold = 1, .maxMetadataBytes = 64 * 1024});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  for (int segment = 0; segment < 4; segment++) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 128; doc++) {
      docs.push_back(flatdoc("id", std::to_string(segment) + "_" + std::to_string(doc),
          "body_w", segment == 3 ? "other" : doc % 2 ? "mixsega" : "mixsega mixsegb"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("2_0", UpdateMessage::COMMIT).success);
  SearchOverridesGuard local(QueryPrep::disableWholeMembershipBypassReuseForTests);
  QueryPrep::disableWholeMembershipBypassReuseForTests = true;
  cache->resize(0);
  auto off = runWholeTopK(helper.getSearchEngine(), "local_whole_segments",
      WholeTopKFamily::INTERSECTION, "mixseg", 10);
  cache->resize(1024 * 1024); cache->resetAdmission();
  QueryPrep::disableWholeMembershipBypassReuseForTests = false;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(4u, reader->segments().size());
  TermQuery a("body_w", "mixsega"), b("body_w", "mixsegb");
  std::array<Query*, 2> required{&a, &b};
  BooleanQuery query(required, {}, {}, {});
  auto seed = [&](std::initializer_list<size_t> ords) {
    MemPool pool;
    Query::Context context(pool, *reader, {}, nullptr,
        FilterKeyContext{.schemaGen = reader->schema()->gen_, .timeZone = {}});
    auto* weight = query.createWeight(context, 0);
    auto* use = context.getFilterUse(query, FilterCache::AdmissionLane::WHOLE);
    for (size_t ord : ords) {
      auto claim = use->probe(ord);
      ASSERT_EQ(FilterCache::Probe::Kind::BUILD, claim.kind());
      use->publishRaw(ord, claim,
          QueryPrep::materializeRawFilter(*weight, nullptr, reader->segments()[ord]), 1'000'000);
    }
  };
  seed({1, 2});
  evictFilterValues(*cache);
  seed({0, 3});
  auto mixed = runWholeTopK(helper.getSearchEngine(), "local_whole_segments",
      WholeTopKFamily::INTERSECTION, "mixseg", 10);
  expectSameWholeTopK(off, mixed);
  EXPECT_EQ(191, mixed.found);
  EXPECT_EQ(0, mixed.hits);
  EXPECT_EQ(4, mixed.bypasses);
  EXPECT_EQ(3, mixed.cardinalityCounts);
  EXPECT_EQ(1, mixed.localCounts);
  EXPECT_EQ(0, mixed.builds + mixed.fallbackSuppliers);
}

TEST_F(SearchEngineTest, wholeTopKCountBackoffBypassKeepsLandedFallback) {
  constexpr std::string_view collection = "whole_topk_count_backoff";
  CollectionHelper helper(collection);
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .minSegmentDocs = 0,
      .admissionThreshold = 1,
      .maxMetadataBytes = 64 * 1024,
  });
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 64; doc++) {
    docs.push_back(flatdoc(
        "id", "topk_backoff_" + std::to_string(doc), "body_w",
        (doc % 4) == 0 ? "s3backa s3backb" : "s3backa"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  TermQuery a("body_w", "s3backa");
  TermQuery b("body_w", "s3backb");
  std::array<Query*, 2> required{&a, &b};
  BooleanQuery query(required, {}, {}, {});
  publishWholeMembershipForTests(*reader, query);
  evictFilterValues(*cache);
  ASSERT_EQ(1u, cache->counters().unrepaidEvictions);

  uint64_t thrashSkips = cache->counters().populationDeferred;
  WholeTopKRun fallback = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::INTERSECTION,
      "s3back", 10);
  EXPECT_EQ(16, fallback.found);
  EXPECT_EQ(0, fallback.bypasses);
  EXPECT_EQ(0, fallback.localCounts);
  EXPECT_EQ(1, fallback.cardinalityCounts);
  EXPECT_EQ(0, fallback.fallbackSuppliers);
  EXPECT_EQ(0, fallback.builds + fallback.hits);
  EXPECT_EQ(thrashSkips, cache->counters().populationDeferred);
}

TEST_F(SearchEngineTest, wholeFieldSortFundsItsOwnMembershipFromSegmentTime) {
  for (bool deleted : {false, true}) for (std::string_view sort : {"sort_i", "sort_s"}) for (bool verify : {false, true}) {
    SCOPED_TRACE(::testing::Message() << deleted << '/' << sort);
    std::string collection = deleted ? "observed_sort_deleted" : "observed_sort";
    collection += sort;
    collection += verify ? "_phrase" : "_terms";
    CollectionHelper helper(collection);
    auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
        .minSegmentDocs = 0, .admissionThreshold = 2});
    helper.getIndexWriter()->snapshots.readers.filterCache = cache;
    std::vector<Doc> docs;
    for (int i = 0; i < 256; i++) {
      docs.push_back(flatdoc("id", std::to_string(i), "body_w",
          i % 2 ? "other" : "observea observeb", "sort_s", std::to_string(255 - i), "sort_i", (int64_t)(255 - i)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    if (deleted) {
      ASSERT_TRUE(helper.deleteByIds({"0"}, UpdateMessage::COMMIT).success);
    }
    auto run = [&] {
      return runWholeFieldSort(helper.getSearchEngine(), collection,
          "observe", sort, qb::ASC, 7, true, false, false, false, verify);
    };
    WholeFieldSortRun off;
    {
      WholeMembershipPlanGuard disable(true);
      off = run();
    }
    auto first = run();
    expectSameWholeFieldSort(off, first);
    EXPECT_EQ(1, first.bypasses);
    EXPECT_EQ(0u, cache->entryCountForTest());
    auto beforeAbsent = cache->counters();
    auto absent = run();
    expectSameWholeFieldSort(off, absent);
    EXPECT_EQ(1, absent.bypasses);
    EXPECT_EQ(0, absent.builds);
    EXPECT_EQ(beforeAbsent.observedCharges + 1, cache->counters().observedCharges);
    EXPECT_EQ(beforeAbsent.assumedCharges, cache->counters().assumedCharges);
    auto ghosts = cache->dump(100, nullptr, true);
    ASSERT_EQ(1u, ghosts.size());
    ASSERT_EQ(1u, ghosts[0].values.size());
    EXPECT_EQ(1u, ghosts[0].values[0].absentCount);
    EXPECT_EQ("absent", ghosts[0].values[0].productionSource);
    auto build = run();
    expectSameWholeFieldSort(off, build);
    EXPECT_EQ(1, build.builds);
    auto before = cache->counters();
    auto hit = run();
    expectSameWholeFieldSort(off, hit);
    EXPECT_EQ(1, hit.hits);
    EXPECT_EQ(1, hit.weightSkips);
    EXPECT_EQ(1, hit.contextsOmitted);
    EXPECT_EQ(0, hit.contextsCreated);
    auto after = cache->counters();
    EXPECT_EQ(before.assumedCredits, after.assumedCredits);
    EXPECT_LE(before.observedCredits, after.observedCredits);
    EXPECT_GE(before.observedCredits + 1, after.observedCredits);
    auto entries = cache->dump(100, nullptr, true);
    ASSERT_EQ(1u, entries.size());
    EXPECT_EQ(1u, entries[0].values[0].absentCount);
    EXPECT_EQ(1u, entries[0].values[0].servedCount);
    EXPECT_EQ(128, entries[0].values[0].rawCardinality);
  }
}

TEST_F(SearchEngineTest,
       wholeFieldSortMembershipMatrixMatchesCacheOff) {
  constexpr std::string_view enabledCollection = "whole_field_sort_matrix";
  constexpr std::string_view disabledCollection =
      "whole_field_sort_matrix_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  enabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});
  indexWholeFieldSortDocs(enabled);
  indexWholeFieldSortDocs(disabled);

  struct Case {
    std::string_view key;
    std::string_view sort;
    qb::SortDir direction;
    int64_t found;
    bool bestFirst;
  };
  constexpr std::array cases{
    Case{"s4nba", "sort_i", qb::ASC, 254, true},
    Case{"s4nbd", "sort_i", qb::DESC, 254, true},
    Case{"s4naa", "sort_i", qb::ASC, 6, true},
    Case{"s4nad", "sort_i", qb::DESC, 6, true},
    Case{"s4sba", "sort_s", qb::ASC, 254, false},
    Case{"s4sbd", "sort_s", qb::DESC, 254, false},
    Case{"s4saa", "sort_s", qb::ASC, 6, false},
    Case{"s4sad", "sort_s", qb::DESC, 6, false},
    Case{"s4multi", "multi_is", qb::ASC, 254, false},
    Case{"s4doc", "_docid_", qb::DESC, 254, false},
  };

  for (const Case& testCase : cases) {
    SCOPED_TRACE(testCase.key);
    WholeFieldSortRun offA = runWholeFieldSort(
        disabled.getSearchEngine(), disabledCollection,
        testCase.key, testCase.sort, testCase.direction,
        7, true, false, true);
    WholeFieldSortRun offB = runWholeFieldSort(
        disabled.getSearchEngine(), disabledCollection,
        testCase.key, testCase.sort, testCase.direction,
        7, true, false, true);
    expectSameWholeFieldSort(offA, offB);
    EXPECT_EQ(0, offA.hits + offA.builds + offA.bypasses + offA.constants
                     + offA.fallbackSuppliers);
    EXPECT_EQ(0, offA.weightSkips + offA.contextsOmitted);
    EXPECT_EQ(1, offA.contextsCreated);

    WholeFieldSortRun bypass = runWholeFieldSort(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, testCase.sort, testCase.direction,
        7, true, false, true);
    auto absent = runWholeFieldSort(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, testCase.sort, testCase.direction,
        7, true, false, true);
    expectSameWholeFieldSort(offA, absent);
    EXPECT_EQ(2, absent.bypasses);
    WholeFieldSortRun build = runWholeFieldSort(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, testCase.sort, testCase.direction,
        7, true, false, true);
    WholeFieldSortRun hit = runWholeFieldSort(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, testCase.sort, testCase.direction,
        7, true, false, true);
    expectSameWholeFieldSort(offA, bypass);
    expectSameWholeFieldSort(offA, build);
    expectSameWholeFieldSort(offA, hit);
    EXPECT_EQ(1, bypass.contextsCreated);
    EXPECT_EQ(1, build.contextsCreated);
    EXPECT_EQ(0, bypass.weightSkips + bypass.contextsOmitted
                     + build.weightSkips + build.contextsOmitted);
    ASSERT_TRUE(hit.found.has_value());
    EXPECT_EQ(testCase.found, *hit.found);
    EXPECT_EQ(2, bypass.bypasses);
    EXPECT_EQ(2, bypass.fallbackSuppliers);
    EXPECT_EQ(2, build.builds);
    EXPECT_EQ(2, hit.hits);
    EXPECT_EQ(1, hit.weightSkips);
    EXPECT_EQ(0, hit.contextsCreated);
    EXPECT_EQ(1, hit.contextsOmitted);
    EXPECT_EQ(testCase.bestFirst ? 2 : 0, build.cachedBestFirst);
    EXPECT_EQ(testCase.bestFirst ? 2 : 0, hit.cachedBestFirst);
    EXPECT_EQ(testCase.bestFirst ? 0 : 2, hit.ladderFallbacks);
  }
}


TEST_F(SearchEngineTest, wholeFieldSortDroppedOptionalSingletonServesResident) {
  constexpr std::string_view enabledCollection = "whole_field_sort_mandopt";
  constexpr std::string_view disabledCollection =
      "whole_field_sort_mandopt_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  enabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});
  indexWholeFieldSortDocs(enabled);
  indexWholeFieldSortDocs(disabled);

  // Unscored optional decoration does not change required membership.
  struct Serving {
    WholeFieldSortQueryShape shape;
    std::string_view key;
  };
  constexpr std::array servingCases{
    Serving{WholeFieldSortQueryShape::FILTER_SINGLETON, "s4expr"},
    Serving{WholeFieldSortQueryShape::MAND_OPT, "s4econ"},
  };
  for (const Serving& testCase : servingCases) {
    SCOPED_TRACE((int)testCase.shape);
    WholeFieldSortRun off = runWholeFieldSort(
        disabled.getSearchEngine(), disabledCollection,
        testCase.key, "sort_i", qb::ASC, 7, true, false, true,
        false, false, false, testCase.shape);
    EXPECT_EQ(0, off.hits + off.builds + off.bypasses);

    auto wire = localReq(enabled.getSearchEngine());
    auto a = qb::match(wire->mr, "body_w", std::string(testCase.key) + "a");
    auto b = qb::match(wire->mr, "body_w", std::string(testCase.key) + "b");
    auto query = testCase.shape == WholeFieldSortQueryShape::FILTER_SINGLETON
        ? qb::boolean(wire->mr, {}, {b}, {}, {a}) : qb::boolean(wire->mr, {a}, {b});
    seedWholeMembership(enabled, query);
    auto hit = runWholeFieldSort(
        enabled.getSearchEngine(), enabledCollection,
        testCase.key, "sort_i", qb::ASC, 7, true, false, true,
        false, false, false, testCase.shape);
    expectSameWholeFieldSort(off, hit);
    ASSERT_TRUE(hit.found.has_value());
    EXPECT_EQ(254, *hit.found);
    EXPECT_EQ(2, hit.hits);
    EXPECT_EQ(2, hit.cachedBestFirst);
    EXPECT_EQ(1, hit.weightSkips);
    EXPECT_EQ(0, hit.contextsCreated);
    EXPECT_EQ(1, hit.contextsOmitted);
  }
}


TEST_F(SearchEngineTest, wholeFieldSortServesSeededMembershipAndObservesAfterClear) {
  constexpr std::string_view enabledCollection = "whole_field_sort_resident";
  constexpr std::string_view disabledCollection =
      "whole_field_sort_resident_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  auto cache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  enabled.getIndexWriter()->snapshots.readers.filterCache = cache;
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});
  indexWholeFieldSortDocs(enabled);
  indexWholeFieldSortDocs(disabled);

  constexpr std::array sorts{
    std::pair{std::string_view("sort_i"), qb::ASC},
    std::pair{std::string_view("sort_s"), qb::DESC},
  };
  auto sortRun = [&](CollectionHelper& helper, std::string_view collection,
                     size_t sort) {
    return runWholeFieldSort(
        helper.getSearchEngine(), collection, "s4resident",
        sorts[sort].first, sorts[sort].second);
  };
  auto conjunction = [](std::pmr::memory_resource& mr) {
    return qb::boolean(mr, {qb::match(mr, "body_w", "s4residenta"),
                            qb::match(mr, "body_w", "s4residentb")});
  };
  auto wire = localReq(enabled.getSearchEngine());
  seedWholeMembership(enabled, conjunction(wire->mr));

  for (size_t sort = 0; sort < sorts.size(); sort++) {
    SCOPED_TRACE(sorts[sort].first);
    WholeFieldSortRun off = sortRun(disabled, disabledCollection, sort);
    auto before = cache->counters();
    WholeFieldSortRun resident = sortRun(enabled, enabledCollection, sort);
    auto after = cache->counters();
    expectSameWholeFieldSort(off, resident);
    ASSERT_TRUE(resident.found.has_value());
    EXPECT_EQ(254, *resident.found);
    EXPECT_EQ(2, resident.hits);
    EXPECT_EQ(sort == 0 ? 2 : 0, resident.cachedBestFirst);
    EXPECT_EQ(sort == 0 ? 0 : 2, resident.ladderFallbacks);
    EXPECT_EQ(0, resident.builds + resident.bypasses);
    EXPECT_EQ(1, resident.weightSkips);
    EXPECT_EQ(0, resident.contextsCreated);
    EXPECT_EQ(1, resident.contextsOmitted);
    EXPECT_EQ(before.hits + 2, after.hits);
    EXPECT_EQ(before.admissions, after.admissions);
    EXPECT_EQ(before.buildAttempts, after.buildAttempts);
  }

  cache->clear();
  auto before = cache->counters();
  auto ordinary = sortRun(enabled, enabledCollection, 0);
  expectSameWholeFieldSort(sortRun(disabled, disabledCollection, 0), ordinary);
  EXPECT_EQ(2, ordinary.bypasses);
  EXPECT_EQ(0, ordinary.hits + ordinary.builds + ordinary.weightSkips);
  EXPECT_EQ(before.observedCharges + 2, cache->counters().observedCharges);
  EXPECT_EQ(before.buildAttempts, cache->counters().buildAttempts);
}


TEST_F(SearchEngineTest,
       wholeFieldSortMultiTermConjunctionEarnsMembership) {
  constexpr std::string_view enabledCollection =
      "whole_field_sort_multiterm";
  constexpr std::string_view disabledCollection =
      "whole_field_sort_multiterm_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  enabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});
  indexWholeFieldSortDocs(enabled);
  indexWholeFieldSortDocs(disabled);

  auto run = [&](SearchEngine& engine, std::string_view collection) {
    return runWholeFieldSort(
        engine, collection, "s4multi", "sort_i", qb::ASC,
        7, true, false, true, false, false, false,
        WholeFieldSortQueryShape::MULTITERM_CONJUNCTION);
  };
  WholeFieldSortRun off = run(
      disabled.getSearchEngine(), disabledCollection);
  WholeFieldSortRun bypass = run(
      enabled.getSearchEngine(), enabledCollection);
  // Its prefix part can be resident first, which makes the whole cheaper to
  // build, so the request that builds is not a fixed one.
  WholeFieldSortRun build = run(
      enabled.getSearchEngine(), enabledCollection);
  for (int32_t i = 0; i < 4 && build.builds == 0; i++) {
    expectSameWholeFieldSort(off, build);
    build = run(enabled.getSearchEngine(), enabledCollection);
  }
  WholeFieldSortRun hit = run(
      enabled.getSearchEngine(), enabledCollection);

  expectSameWholeFieldSort(off, bypass);
  expectSameWholeFieldSort(off, build);
  expectSameWholeFieldSort(off, hit);
  EXPECT_EQ(2, bypass.bypasses);
  EXPECT_EQ(2, build.builds);
  EXPECT_EQ(2, hit.hits);
  EXPECT_EQ(2, build.cachedBestFirst);
  EXPECT_EQ(2, hit.cachedBestFirst);
  EXPECT_EQ(1, bypass.contextsCreated);
  EXPECT_EQ(1, build.contextsCreated);
  EXPECT_EQ(0, bypass.weightSkips + build.weightSkips);
  EXPECT_EQ(1, hit.weightSkips);
  EXPECT_EQ(1, hit.contextsOmitted);
  EXPECT_EQ(0, hit.contextsCreated);
}

TEST_F(SearchEngineTest, wholeFieldSortPartialResidencyKeepsOrdinaryPath) {
  constexpr std::string_view enabledCollection =
      "whole_field_sort_partial";
  constexpr std::string_view disabledCollection =
      "whole_field_sort_partial_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  enabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});

  auto addSegment = [](CollectionHelper& helper, int32_t segment) {
    std::vector<Doc> docs;
    for (int32_t local = 0; local < 64; local++) {
      int32_t global = segment * 64 + local;
      docs.push_back(flatdoc(
          "id", "s4partial_" + std::to_string(global),
          "body_w", (local & 1) == 0
              ? "s4parta s4partb" : "other",
          "sort_i", (int64_t)((global * 23) % 29)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  };
  addSegment(enabled, 0);
  addSegment(disabled, 0);

  for (int round = 0; round < 3; round++) {
    runWholeFieldSort(
        enabled.getSearchEngine(), enabledCollection,
        "s4part", "sort_i", qb::ASC, 7, true, false, true);
  }
  addSegment(enabled, 1);
  addSegment(disabled, 1);

  WholeFieldSortRun off = runWholeFieldSort(
      disabled.getSearchEngine(), disabledCollection,
      "s4part", "sort_i", qb::ASC, 7, true, false, true);
  WholeFieldSortRun partial = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4part", "sort_i", qb::ASC, 7, true, false, true);
  expectSameWholeFieldSort(off, partial);
  EXPECT_EQ(1, partial.hits);
  EXPECT_EQ(1, partial.bypasses);
  EXPECT_EQ(0, partial.builds);
  EXPECT_EQ(0, partial.weightSkips + partial.contextsOmitted);
  EXPECT_EQ(1, partial.contextsCreated);
}

TEST_F(SearchEngineTest, wholeFieldSortContinuationGatesAndScoreExclusions) {
  constexpr std::string_view enabledCollection = "whole_field_sort_routes";
  constexpr std::string_view disabledCollection =
      "whole_field_sort_routes_off";
  CollectionHelper enabled(enabledCollection);
  CollectionHelper disabled(disabledCollection);
  auto cache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  enabled.getIndexWriter()->snapshots.readers.filterCache = cache;
  disabled.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0, .minSegmentDocs = 0});
  indexWholeFieldSortDocs(enabled);
  indexWholeFieldSortDocs(disabled);

  auto offEconomic = runWholeFieldSort(
      disabled.getSearchEngine(), disabledCollection,
      "s4econ", "sort_i", qb::ASC, 127, true);
  auto economicBypass = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4econ", "sort_i", qb::ASC, 127, true);
  runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4econ", "sort_i", qb::ASC, 127, true);
  auto economicBuild = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4econ", "sort_i", qb::ASC, 127, true);
  auto economicHit = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4econ", "sort_i", qb::ASC, 127, true);
  expectSameWholeFieldSort(offEconomic, economicBypass);
  expectSameWholeFieldSort(offEconomic, economicBuild);
  expectSameWholeFieldSort(offEconomic, economicHit);
  EXPECT_EQ(2, economicBypass.bypasses);
  EXPECT_EQ(2, economicBuild.builds);
  EXPECT_EQ(2, economicHit.hits);

  auto offExpression = runWholeFieldSort(
      disabled.getSearchEngine(), disabledCollection,
      "s4expr", "add(sort_i,0)", qb::DESC, 9, true,
      false, true);
  runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4expr", "add(sort_i,0)", qb::DESC, 9, true,
      false, true);
  runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4expr", "add(sort_i,0)", qb::DESC, 9, true,
      false, true);
  auto expressionBuild = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4expr", "add(sort_i,0)", qb::DESC, 9, true,
      false, true);
  auto expressionHit = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4expr", "add(sort_i,0)", qb::DESC, 9, true,
      false, true);
  expectSameWholeFieldSort(offExpression, expressionBuild);
  expectSameWholeFieldSort(offExpression, expressionHit);
  EXPECT_EQ(2, expressionBuild.builds);
  EXPECT_EQ(2, expressionHit.hits);
  EXPECT_EQ(0, expressionHit.cachedBestFirst);
  EXPECT_EQ(2, expressionHit.ladderFallbacks);
  EXPECT_EQ(offExpression.found, expressionHit.found);

  auto offNoCount = runWholeFieldSort(
      disabled.getSearchEngine(), disabledCollection,
      "s4nocount", "sort_i", qb::ASC, 7, false,
      false, true);
  runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4nocount", "sort_i", qb::ASC, 7, false,
      false, true);
  runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4nocount", "sort_i", qb::ASC, 7, false,
      false, true);
  auto noCountBuild = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4nocount", "sort_i", qb::ASC, 7, false,
      false, true);
  auto noCountHit = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4nocount", "sort_i", qb::ASC, 7, false,
      false, true);
  expectSameWholeFieldSort(offNoCount, noCountBuild);
  expectSameWholeFieldSort(offNoCount, noCountHit);
  EXPECT_FALSE(noCountHit.found.has_value());
  EXPECT_EQ(2, noCountBuild.cachedBestFirst);
  EXPECT_EQ(2, noCountHit.cachedBestFirst);

  for (const auto& scored : {
           std::tuple{"s4getscores", "sort_i", qb::ASC, true},
           std::tuple{"s4scoresort", "score", qb::DESC, false},
           std::tuple{"s4scoreexpr", "add(score,sort_i)", qb::DESC, false}}) {
    auto [key, sort, direction, getScores] = scored;
    auto off = runWholeFieldSort(
        disabled.getSearchEngine(), disabledCollection,
        key, sort, direction, 7, false, getScores, true);
    for (int round = 0; round < 3; round++) {
      auto actual = runWholeFieldSort(
          enabled.getSearchEngine(), enabledCollection,
          key, sort, direction, 7, false, getScores, true);
      expectSameWholeFieldSort(off, actual);
      EXPECT_EQ(0, actual.hits + actual.builds + actual.bypasses + actual.constants
                       + actual.fallbackSuppliers);
    }
  }

  auto offSubOp = runWholeFieldSort(
      disabled.getSearchEngine(), disabledCollection,
      "s4subop", "sort_i", qb::ASC, 7, true,
      false, true, true);
  for (int round = 0; round < 3; round++) {
    auto actual = runWholeFieldSort(
        enabled.getSearchEngine(), enabledCollection,
        "s4subop", "sort_i", qb::ASC, 7, true,
        false, true, true);
    expectSameWholeFieldSort(offSubOp, actual);
    EXPECT_EQ(0, actual.hits + actual.builds + actual.bypasses + actual.constants
                     + actual.fallbackSuppliers);
  }

  auto offEmpty = runWholeFieldSort(
      disabled.getSearchEngine(), disabledCollection,
      "s4empty", "sort_i", qb::ASC, 7, true, false, true);
  auto emptyBypass = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4empty", "sort_i", qb::ASC, 7, true, false, true);
  auto emptyBuild = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4empty", "sort_i", qb::ASC, 7, true, false, true);
  auto emptyHit = runWholeFieldSort(
      enabled.getSearchEngine(), enabledCollection,
      "s4empty", "sort_i", qb::ASC, 7, true, false, true);
  expectSameWholeFieldSort(offEmpty, emptyBypass);
  expectSameWholeFieldSort(offEmpty, emptyBuild);
  expectSameWholeFieldSort(offEmpty, emptyHit);
  EXPECT_TRUE(emptyHit.ids.empty());
  EXPECT_EQ(0, *emptyHit.found);
  // Every clause of the disjunction is dead, so the membership count is a
  // constant zero per segment. The constant preempts cache routing entirely
  // and the sort itself serves through the ladder.
  EXPECT_EQ(2, emptyBypass.constants);
  EXPECT_EQ(2, emptyBuild.constants);
  EXPECT_EQ(2, emptyHit.constants);
  EXPECT_EQ(0, emptyBypass.bypasses + emptyBuild.builds + emptyHit.hits);
  EXPECT_EQ(0, emptyBuild.cachedBestFirst + emptyHit.cachedBestFirst);
  // Cached storage serves the empty sort without the ladder.
  EXPECT_EQ(cachedStorage() ? 0 : 2, emptyBuild.ladderFallbacks);
  EXPECT_EQ(cachedStorage() ? 0 : 2, emptyHit.ladderFallbacks);
}

TEST_F(SearchEngineTest, uncacheableFieldSortKeepsItsOrdinarySource) {
  CollectionHelper helper("uncacheable_field_sort");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int i = 0; i < 8; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "body_w", "alpha", "sort_i", (int64_t)i));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto run = [&](bool disabled) {
    WholeMembershipPlanGuard guard(disabled);
    auto makeRequest = [&] {
      auto req = localReq(helper.getSearchEngine());
      req->collection("uncacheable_field_sort");
      auto& top = req->topDocs("q").exprQuery("rescore(body_w:alpha,sort_i,min_score=4)")
          .countLimit().fields({"id"}).limit(3);
      qb::sort(top, "sort_i", qb::ASC);
      req->reader = helper.getIndexWriter()->snapshots.readers.getReader();
      req->schema = req->reader->schema();
      return req;
    };
    auto inspection = makeRequest();
    auto* root = ProtobufSearchParser(*inspection).parse();
    ReadFrameBinding inspectionReads(ReadFrame::independent(&inspection->readScope));
    inspection->materialize();
    auto* op = dynamic_cast<TopDocsReq*>(root->subOps.at("q"));
    ASSERT_NE(nullptr, op);
    EXPECT_FALSE(op->weight->needsPrepare());
    EXPECT_FALSE(op->wholeMembershipPlan.hasCacheUse());
    auto req = makeRequest();
    req->execute(false); EXPECT_OK(req);
    EXPECT_EQ(4, req->getMatchCount("q"));
    EXPECT_EQ((std::vector<std::string>{"4", "5", "6"}), resultIds(*req, "q"));
  };
  run(true);
  run(false);
  run(false);
  EXPECT_EQ(0u, cache->entryCountForTest());
  EXPECT_EQ(0u, cache->counters().buildAttempts);
}

TEST_F(SearchEngineTest, wholeFieldSortConstantFactFallsBackWithoutCacheUse) {
  constexpr std::string_view collection = "whole_field_sort_constant";
  CollectionHelper helper(collection);
  auto cache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 64; doc++) {
    docs.push_back(flatdoc(
        "id", "constant_sort_" + std::to_string(doc),
        "body_w", (doc & 1) == 0 ? "constant" : "other",
        "sort_i", (int64_t)((doc * 13) % 19)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  std::vector<std::string> expected;
  for (int round = 0; round < 3; round++) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").matchQuery(
        "body_w", "constant").countLimit().fields({"id"}).limit(9);
    qb::sort(topDocs, "sort_i", qb::ASC);
    SkipStatsGuard stats;
    req->execute(false);
    ASSERT_OK(req);
    if (round == 0) expected = resultIds(*req, "q");
    EXPECT_EQ(expected, resultIds(*req, "q"));
    EXPECT_EQ(32, req->getMatchCount("q"));
    EXPECT_EQ(1, SkipStats::wholeFieldSortConstant);
    EXPECT_EQ(1, SkipStats::wholeFieldSortLadderFallbacks);
    EXPECT_EQ(0, SkipStats::wholeFieldSortHits
                     + SkipStats::wholeFieldSortBuilds
                     + SkipStats::wholeFieldSortBypasses
                     + SkipStats::wholeFieldSortBestFirstActivations);
  }
  EXPECT_EQ(0u, cache->entryCountForTest());
  EXPECT_EQ(0u, cache->counters().buildAttempts);
}

TEST_F(SearchEngineTest, wholeFieldSortBackoffBypassKeepsLandedFallback) {
  constexpr std::string_view collection = "whole_field_sort_backoff";
  CollectionHelper helper(collection);
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .minSegmentDocs = 0,
      .admissionThreshold = 1,
      .maxMetadataBytes = 64 * 1024,
  });
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 128; doc++) {
    docs.push_back(flatdoc(
        "id", "backoff_sort_" + std::to_string(doc),
        "body_w", (doc & 1) == 0
            ? "s4backoffa s4backoffb" : "other",
        "sort_i", (int64_t)((doc * 29) % 31)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  TermQuery a("body_w", "s4backoffa");
  std::array<std::string_view, 2> phraseTerms{
      "s4backoffa", "s4backoffb"};
  std::array<int32_t, 2> phrasePositions{0, 1};
  PhraseQuery phrase("body_w", phraseTerms, phrasePositions);
  std::array<Query*, 2> required{&phrase, &a};
  BooleanQuery query(required, {}, {}, {});
  publishWholeMembershipForTests(*reader, query);
  evictFilterValues(*cache);
  ASSERT_EQ(1u, cache->counters().unrepaidEvictions);

  uint64_t thrashSkips = cache->counters().populationDeferred;
  WholeFieldSortRun fallback = runWholeFieldSort(
      helper.getSearchEngine(), collection,
      "s4backoff", "sort_i", qb::ASC, 9, true,
      false, false, false, true);
  EXPECT_EQ(9u, fallback.ids.size());
  EXPECT_EQ(64, *fallback.found);
  EXPECT_EQ(1, fallback.bypasses);
  EXPECT_EQ(1, fallback.fallbackSuppliers);
  EXPECT_EQ(0, fallback.builds + fallback.hits
                   + fallback.cachedBestFirst);
  EXPECT_EQ(thrashSkips + 1, cache->counters().populationDeferred);
}

TEST_F(SearchEngineTest, wholeFieldSortHitComposesFusionDomainOnce) {
  constexpr std::string_view collection = "whole_field_sort_fusion";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  indexWholeFieldSortDocs(helper);

  struct FusionRun {
    std::vector<std::string> ids;
    int64_t found;
    int64_t hits;
    int64_t cachedBestFirst;
  };
  auto runFusion = [&](bool disableWhole) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& fusion =
        req->topDocs("f").rawOp().kind.emplace<api::Fusion>();
    auto& mr = req->mr;
    fusion.limit = 9;
    fusion.count_limit = -1;
    fusion.method.emplace<api::RrfFusion>().k = 60;

    std::string_view* fields = build::allocArray(fusion.fields, 1, mr);
    fields[0] = build::arenaStr(mr, "id");

    using SourcePair = std::pair<std::string_view, api::TopDocs>;
    SourcePair* sourcePair = (SourcePair*) mr.allocate(
        sizeof(SourcePair), alignof(SourcePair));
    std::uninitialized_value_construct_n(sourcePair, 1);
    sourcePair[0].first = build::arenaStr(mr, "sorted");
    fusion.sources = api::map_view<std::string_view, api::TopDocs>(
        std::span<const SourcePair>(sourcePair, 1));
    api::TopDocs& source = sourcePair[0].second;
    source.limit = 200;
    source.count_limit = -1;
    auto query = qb::boolean(
        mr, {}, {qb::match(mr, "body_w", "s4fusiona"),
                 qb::match(mr, "body_w", "s4fusionb")});
    auto* storedQuery = (api::Query*) mr.allocate(
        sizeof(api::Query), alignof(api::Query));
    new (storedQuery) api::Query(query);
    source.query = storedQuery;
    api::SortSpec* sorts = build::allocArray(source.sort, 1, mr);
    sorts[0].expr = build::arenaStr(mr, "sort_i");
    sorts[0].dir = api::SortSpec::SortDir::ASC;

    api::Filter* filters = build::allocArray(fusion.filter, 1, mr);
    auto* storedFilter = (api::Query*) mr.allocate(
        sizeof(api::Query), alignof(api::Query));
    new (storedFilter) api::Query(qb::match(mr, "keep_s", "yes"));
    filters[0].query = storedFilter;

    WholeMembershipPlanGuard wholeGuard(disableWhole);
    BestFirstGuard bestFirstGuard(false, true);
    SkipStatsGuard stats;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return FusionRun{
      resultIds(*req, "f"), req->getMatchCount("f"),
      SkipStats::wholeFieldSortHits,
      SkipStats::wholeFieldSortBestFirstActivations,
    };
  };

  FusionRun reference = runFusion(true);
  for (int round = 0; round < 3; round++) {
    runWholeFieldSort(
        helper.getSearchEngine(), collection,
        "s4fusion", "sort_i", qb::ASC, 9, true,
        false, true);
  }
  FusionRun hit = runFusion(false);
  EXPECT_EQ(reference.ids, hit.ids);
  EXPECT_EQ(reference.found, hit.found);
  EXPECT_EQ(126, hit.found);
  EXPECT_EQ(2, hit.hits);
  EXPECT_EQ(2, hit.cachedBestFirst);
}

TEST_F(SearchEngineTest, singleTermLimitZeroFacetFallsBackOnCacheMiss) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  docs.reserve(256);
  for (int32_t i = 0; i < 256; i++) {
    std::string body = (i % 3) == 0 ? "needle filler" : "filler";
    std::string color = (i % 2) == 0 ? "red" : "blue";
    docs.push_back(flatdoc("id", "bdf_" + std::to_string(i),
                           "foo_w", body, "color_s", color));
  }
  helper.indexAll(docs, UpdateMessage::COMMIT);

  bool savedStats = SkipStats::enabled;
  SkipStats::enabled = true;
  SkipStats::reset();

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  auto& q = req->topDocs("q").matchQuery("foo_w", "needle").countLimit().limit(0);
  q.facet("colors", "color_s").limit(-1);
  req->execute(false);

  ASSERT_OK(req);
  EXPECT_EQ(86, req->getMatchCount("q"));
  const auto& docsOut = *req->docList("q");
  const auto& facet = std::get<luxir::api::FacetResult>(docsOut.ops.at("colors")->kind);
  int64_t facetTotal = 0;
  for (auto c : facet.counts) facetTotal += c;
  EXPECT_EQ(86, facetTotal);
  EXPECT_EQ(0, SkipStats::exactDomainDocSetCollections);
  EXPECT_GT(SkipStats::exactDomainStreamFallbacks, 0);
  EXPECT_GT(SkipStats::bulkDomainWindowsFed, 0);

  SkipStats::enabled = savedStats;
}

TEST_F(SearchEngineTest, basic) {
  bool para = true;

  CollectionHelper helper;
  helper.index(flatdoc("foo_w","how now brown cow", "foo_i", 17, "color_s","red", "colors_ss", "red", "prices_is", vec_i(20, 35, 45)),UpdateMessage::COMMIT);
  helper.index(flatdoc("foo_w","charlie brown", "foo_i", 23, "color_s","blue", "prices_is", 35),UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("foo_w","brown", "foo_i", 5, "color_s","brown", "colors_ss",vecs("red","black")),UpdateMessage::COMMIT);
  // should be 2 segments now.

  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->requestId("myrequestid");

    req->topDocs("q").matchQuery("foo_w", "brown").withStats()
        .fields({"foo_i", "color_s", "colors_ss", "prices_is"});
    size_t ncols = 4 + 1; // 4 requested fields + _score_

    req->facet("f", "foo_i");
    facetMissing(req->facet("f2", "prices_is")); // include missing values in the facet
    facetMissing(req->facet("f3", "noexist_i")); // include missing values in the facet
    auto& f4 = req->facet("f4", "color_s").limit(-1);
    f4.avg("avgsub", "foo_i");
    qb::sort(f4, "avgsub", qb::ASC); // sort by avg ascending
    req->facet("f5", "colors_ss");
    req->facet("f6", "prices_is").mincount(2);
    req->facet("f7", "colors_ss").mincount(2);
    req->rangeFacet("f8", "foo_i").range(-5, 34, 20);
    req->facet("f9", "foo_w");
    req->avg("avg", "foo_i");

    req->execute(para);
    // LOG_DEBUG("ENGINE REQ: {}", req->toString());

    const auto& resp = req->responses[0]->proto;
    ASSERT_EQ(req->proto.request_id, resp.request_id);
    const auto& docs = *req->docList("q");
    ASSERT_EQ(3, docs.found.value_or(0));
    ASSERT_EQ(ncols, docs.columns.size());

    // Accessors: column arms (columns is a plain map) and facet arms (ops is indirect).
    auto colI = [&](const char* n) -> const luxir::api::ColInt& {
      return std::get<luxir::api::ColInt>(docs.columns.at(n).kind);
    };
    auto colS = [&](const char* n) -> const luxir::api::ColStr& {
      return std::get<luxir::api::ColStr>(docs.columns.at(n).kind);
    };
    auto multiS = [&](const char* n) -> const luxir::api::ArrArrStr& {
      return std::get<luxir::api::ArrArrStr>(docs.columns.at(n).kind);
    };
    auto multiI = [&](const char* n) -> const luxir::api::ArrArrInt& {
      return std::get<luxir::api::ArrArrInt>(docs.columns.at(n).kind);
    };
    auto facetOf = [&](const char* n) -> const luxir::api::FacetResult& {
      return std::get<luxir::api::FacetResult>(resp.ops.at(n)->kind);
    };
    auto fBidsI = [&](const char* n) -> const luxir::api::ColInt& {
      return std::get<luxir::api::ColInt>(facetOf(n).bucket_ids->kind);
    };
    auto fBidsS = [&](const char* n) -> const luxir::api::ColStr& {
      return std::get<luxir::api::ColStr>(facetOf(n).bucket_ids->kind);
    };
    auto fBidsMultiI = [&](const char* n) -> const luxir::api::ArrArrInt& {
      return std::get<luxir::api::ArrArrInt>(facetOf(n).bucket_ids->kind);
    };

    // docs will be ordered by shortest field first since term freq is same for all.
    ASSERT_EQ(5, colI("foo_i").v[0]);
    ASSERT_EQ("brown", colS("color_s").v[0]);
    ASSERT_EQ(23, colI("foo_i").v[1]);
    ASSERT_EQ("blue", colS("color_s").v[1]);
    ASSERT_EQ(17, colI("foo_i").v[2]);
    ASSERT_EQ("red", colS("color_s").v[2]);

    // check the multi-valued strings
    ASSERT_EQ(2, multiS("colors_ss").v[0].v.size());
    ASSERT_EQ("black", multiS("colors_ss").v[0].v[0]);
    ASSERT_EQ(0, multiS("colors_ss").v[1].v.size()); // missing for this doc
    ASSERT_EQ(1, multiS("colors_ss").v[2].v.size()); // single-valued for this doc
    ASSERT_EQ("red", multiS("colors_ss").v[2].v[0]);

    // check the multi-valued integers
    ASSERT_EQ(3, multiI("prices_is").v[2].v.size());
    ASSERT_EQ(20, multiI("prices_is").v[2].v[0]);
    ASSERT_EQ(35, multiI("prices_is").v[2].v[1]);
    ASSERT_EQ(45, multiI("prices_is").v[2].v[2]);
    ASSERT_EQ(1, multiI("prices_is").v[1].v.size()); // single-valued for this doc
    ASSERT_EQ(35, multiI("prices_is").v[1].v[0]);
    ASSERT_EQ(0, multiI("prices_is").v[0].v.size()); // missing for this doc

    // check the facet
    ASSERT_EQ(3, fBidsI("f").v.size());
    ASSERT_EQ(5, fBidsI("f").v[0]);
    ASSERT_EQ(17, fBidsI("f").v[1]);
    ASSERT_EQ(23, fBidsI("f").v[2]);
    ASSERT_EQ(3, facetOf("f").counts.size());
    ASSERT_EQ(1, facetOf("f").counts.at(0));
    ASSERT_EQ(1, facetOf("f").counts.at(1));
    ASSERT_EQ(1, facetOf("f").counts.at(2));
    //check for the abscence of missing
    ASSERT_FALSE(facetOf("f").missing.has_value());

    // check the second facet
    ASSERT_EQ(3, fBidsI("f2").v.size());
    ASSERT_EQ(35, fBidsI("f2").v[0]);
    ASSERT_EQ(20, fBidsI("f2").v[1]);
    ASSERT_EQ(45, fBidsI("f2").v[2]);
    ASSERT_EQ(3, facetOf("f2").counts.size());
    ASSERT_EQ(2, facetOf("f2").counts.at(0));
    ASSERT_EQ(1, facetOf("f2").counts.at(1));
    ASSERT_EQ(1, facetOf("f2").counts.at(2));
    ASSERT_EQ(1, facetOf("f2").missing.value());

    //check the third facet
    ASSERT_EQ(0, fBidsI("f3").v.size());
    ASSERT_EQ(3, facetOf("f3").missing.value());

    // check the fourth facet
    ASSERT_EQ(3, fBidsS("f4").v.size());
    ASSERT_EQ("brown", fBidsS("f4").v[0]);
    ASSERT_EQ("red", fBidsS("f4").v[1]);
    ASSERT_EQ("blue", fBidsS("f4").v[2]);
    ASSERT_EQ(3, facetOf("f4").counts.size());
    ASSERT_EQ(1, facetOf("f4").counts.at(0));
    ASSERT_EQ(1, facetOf("f4").counts.at(1));
    ASSERT_EQ(1, facetOf("f4").counts.at(2));
    // check the sub-op avg
    const auto& avgsub = std::get<luxir::api::ArrVal>(
        facetOf("f4").ops.at("avgsub")->kind).v;
    ASSERT_EQ(3, avgsub.size());
    ASSERT_EQ(5, avgsub[0].asDouble());
    ASSERT_EQ(17, avgsub[1].asDouble());
    ASSERT_EQ(23, avgsub[2].asDouble());

    // check the fifth facet
    ASSERT_EQ(2, fBidsS("f5").v.size());
    ASSERT_EQ("red", fBidsS("f5").v[0]);
    ASSERT_EQ("black", fBidsS("f5").v[1]);
    ASSERT_EQ(2, facetOf("f5").counts.size());
    ASSERT_EQ(2, facetOf("f5").counts.at(0));
    ASSERT_EQ(1, facetOf("f5").counts.at(1));

    //check the sixth facet
    ASSERT_EQ(1, fBidsI("f6").v.size());
    ASSERT_EQ(35, fBidsI("f6").v[0]);
    ASSERT_EQ(1, facetOf("f6").counts.size());
    ASSERT_EQ(2, facetOf("f6").counts.at(0));

    //check the seventh facet
    ASSERT_EQ(1, fBidsS("f7").v.size());
    ASSERT_EQ("red", fBidsS("f7").v[0]);
    ASSERT_EQ(1, facetOf("f7").counts.size());
    ASSERT_EQ(2, facetOf("f7").counts.at(0));

    //check the eighth facet
    ASSERT_EQ(2, fBidsMultiI("f8").v.size());
    ASSERT_EQ(-5, fBidsMultiI("f8").v[0].v[0]);
    ASSERT_EQ(15, fBidsMultiI("f8").v[0].v[1]);
    ASSERT_EQ(15, fBidsMultiI("f8").v[1].v[0]);
    ASSERT_EQ(34, fBidsMultiI("f8").v[1].v[1]);
    ASSERT_EQ(2, facetOf("f8").counts.size());
    ASSERT_EQ(1, facetOf("f8").counts.at(0));
    ASSERT_EQ(2, facetOf("f8").counts.at(1));

    //check the ninth facet
    ASSERT_EQ(5, fBidsS("f9").v.size());
    ASSERT_EQ("brown", fBidsS("f9").v[0]);
    ASSERT_EQ("charlie", fBidsS("f9").v[1]);
    ASSERT_EQ("cow", fBidsS("f9").v[2]);
    ASSERT_EQ("how", fBidsS("f9").v[3]);
    ASSERT_EQ("now", fBidsS("f9").v[4]);
    ASSERT_EQ(5, facetOf("f9").counts.size());
    ASSERT_EQ(3, facetOf("f9").counts.at(0));
    ASSERT_EQ(1, facetOf("f9").counts.at(1));
    ASSERT_EQ(1, facetOf("f9").counts.at(2));
    ASSERT_EQ(1, facetOf("f9").counts.at(3));
    ASSERT_EQ(1, facetOf("f9").counts.at(4));

    // check the avg
    ASSERT_EQ(resp.ops.at("avg")->asDouble(), 15);
  }


#ifdef REMOVED
  // FIXME
  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->requestId("myrequestid");

    req->topDocs("q").matchQuery("foo_w", "brown").withStats()
        .fields({"foo_i", "color_s", "colors_ss"});

    req->facet("f", "foo_i").limit(2);
    req->facet("f2", "foo_i").limit(1);

    req->execute(para);
    // LOG_DEBUG("ENGINE REQ: {}", req->toString());

    const auto& resp = req->responses[0]->proto;
    auto fBidsI = [&](const char* n) -> const luxir::api::ColInt& {
      return std::get<luxir::api::ColInt>(std::get<luxir::api::FacetResult>(resp.ops.at(n)->kind).bucket_ids->kind);
    };
    auto fCounts = [&](const char* n) -> const auto& {
      return std::get<luxir::api::FacetResult>(resp.ops.at(n)->kind).counts;
    };

    // check the facet
    ASSERT_EQ(2, fBidsI("f").v.size());
    ASSERT_EQ(5, fBidsI("f").v[0]);
    ASSERT_EQ(17, fBidsI("f").v[1]);
    ASSERT_EQ(2, fCounts("f").size());
    ASSERT_EQ(1, fCounts("f").at(0));
    ASSERT_EQ(1, fCounts("f").at(1));

    //check the second facet
    ASSERT_EQ(1, fBidsI("f2").v.size());
    ASSERT_EQ(5, fBidsI("f2").v[0]);
    ASSERT_EQ(1, fCounts("f2").size());
    ASSERT_EQ(1, fCounts("f2").at(0));
  }
#endif


  // now lets do the same request, but try to get multiple responses.
  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->requestId("myrequestid");
    req->topDocs("q").matchQuery("foo_w", "brown").withStats()
        .fields({"foo_i", "color_s"}).batchSize(2);

    req->execute(para);
// LOG_DEBUG("ENGINE REQ: {}", req->toString());

    ASSERT_EQ(req->proto.request_id, req->responses[0]->proto.request_id);
    const auto& docs = *req->docList("q");
    auto colI = [&](const char* n) -> const luxir::api::ColInt& {
      return std::get<luxir::api::ColInt>(docs.columns.at(n).kind);
    };
    auto colS = [&](const char* n) -> const luxir::api::ColStr& {
      return std::get<luxir::api::ColStr>(docs.columns.at(n).kind);
    };
    ASSERT_EQ(3, docs.found.value_or(0));
    ASSERT_EQ(3, docs.columns.size());

    // docs will be ordered by shortest field first since term freq is same for all.
    ASSERT_EQ(2, colI("foo_i").v.size());  // only the first 2 docs this time.  should I explicitly return the number of docs in this batch?
    ASSERT_EQ(2, colS("color_s").v.size());  // only the first 2 docs this time.  should I explicitly return the number of docs in this batch?
    ASSERT_EQ(5, colI("foo_i").v[0]);
    ASSERT_EQ("brown", colS("color_s").v[0]);
    ASSERT_EQ(23, colI("foo_i").v[1]);
    ASSERT_EQ("blue", colS("color_s").v[1]);
    // check that "more" flags are set both at DocList level and at Response level
    ASSERT_TRUE(docs.more);
    ASSERT_TRUE(req->responses[0]->proto.more);


    ASSERT_EQ(req->proto.request_id, req->responses[1]->proto.request_id);
    const auto& docs2 = std::get<luxir::api::DocList>(req->responses[1]->proto.ops.at("q")->kind);
    auto colI2 = [&](const char* n) -> const luxir::api::ColInt& {
      return std::get<luxir::api::ColInt>(docs2.columns.at(n).kind);
    };
    auto colS2 = [&](const char* n) -> const luxir::api::ColStr& {
      return std::get<luxir::api::ColStr>(docs2.columns.at(n).kind);
    };
    ASSERT_EQ(3, docs2.found.value_or(0));
    ASSERT_EQ(2, docs2.offset);
    ASSERT_EQ(3, docs2.columns.size());
    ASSERT_EQ(1, colI2("foo_i").v.size());  // only the first 2 docs this time.  should I explicitly return the number of docs in this batch?
    ASSERT_EQ(1, colS2("color_s").v.size());

    // docs will be ordered by shortest field first since term freq is same for all.
    ASSERT_EQ(17, colI2("foo_i").v[0]);
    ASSERT_EQ("red", colS2("color_s").v[0]);
    // check that more flags are false at DocList level and at Response level
    ASSERT_FALSE(docs2.more);
    ASSERT_FALSE(req->responses[1]->proto.more);
  }

  {
    // new let's try for 3 responses

    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->requestId("myrequestid");
    req->topDocs("q").matchQuery("foo_w", "brown").withStats()
        .fields({"foo_i", "color_s"}).batchSize(1).limit(7);

    req->execute(para);
    ASSERT_EQ(3, req->responses.size());
    // check offsets are correct
    ASSERT_EQ(0, std::get<luxir::api::DocList>(req->responses[0]->proto.ops.at("q")->kind).offset);
    ASSERT_EQ(1, std::get<luxir::api::DocList>(req->responses[1]->proto.ops.at("q")->kind).offset);
    ASSERT_EQ(2, std::get<luxir::api::DocList>(req->responses[2]->proto.ops.at("q")->kind).offset);
  }
}

TEST_F(SearchEngineTest, forcePrepareWrapperMatchesChild) {
  CollectionHelper helper;
  helper.index(flatdoc("foo_w", "how now brown cow", "foo_i", 17, "color_s", "red"), UpdateMessage::COMMIT);
  helper.index(flatdoc("foo_w", "charlie brown", "foo_i", 23, "color_s", "blue"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("foo_w", "brown", "foo_i", 5, "color_s", "brown"), UpdateMessage::COMMIT);

  auto addBrownTopDocs = [](OpCursor& cur) {
    cur.withStats().fields({"foo_i", "color_s"}).matchQuery("foo_w", "brown");
  };

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  addBrownTopDocs(req->topDocs("normal"));
  req->execute();
  ASSERT_EQ(1, req->responses.size()) << req->toString();
  ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();

  // Same query through the prepared path: the engine test seam wraps each
  // top-docs root in ForcePrepareQuery (the wrapper is not on the wire).
  auto forcedReq = localReq(luxirNode->getSearchEngine());
  forcedReq->testForcePrepare = true;
  forcedReq->collection("main");
  auto& forced = forcedReq->topDocs("forced");
  addBrownTopDocs(forced);
  forced.facet("colors", "color_s").limit(-1);
  forcedReq->execute();
  ASSERT_EQ(1, forcedReq->responses.size()) << forcedReq->toString();
  ASSERT_FALSE(hasError(forcedReq->responses[0]->proto)) << forcedReq->toString();

  const auto& normalDocs = *req->docList("normal");
  const auto& forcedDocs = *forcedReq->docList("forced");
  ASSERT_EQ(normalDocs.found.value_or(0), forcedDocs.found.value_or(0));

  const auto& normalFoo = std::get<luxir::api::ColInt>(normalDocs.columns.at("foo_i").kind).v;
  const auto& forcedFoo = std::get<luxir::api::ColInt>(forcedDocs.columns.at("foo_i").kind).v;
  ASSERT_EQ(normalFoo.size(), forcedFoo.size());
  for (size_t i = 0; i < normalFoo.size(); i++) {
    EXPECT_EQ(normalFoo[i], forcedFoo[i]);
  }

  const auto& normalColor = std::get<luxir::api::ColStr>(normalDocs.columns.at("color_s").kind).v;
  const auto& forcedColor = std::get<luxir::api::ColStr>(forcedDocs.columns.at("color_s").kind).v;
  ASSERT_EQ(normalColor.size(), forcedColor.size());
  for (size_t i = 0; i < normalColor.size(); i++) {
    EXPECT_EQ(normalColor[i], forcedColor[i]);
  }

  const auto& normalScore = std::get<luxir::api::ColFloat>(normalDocs.columns.at("_score_").kind).v;
  const auto& forcedScore = std::get<luxir::api::ColFloat>(forcedDocs.columns.at("_score_").kind).v;
  ASSERT_EQ(normalScore.size(), forcedScore.size());
  for (size_t i = 0; i < normalScore.size(); i++) {
    EXPECT_FLOAT_EQ(normalScore[i], forcedScore[i]);
  }

  const auto& facet = std::get<luxir::api::FacetResult>(forcedDocs.ops.at("colors")->kind);
  const auto& facetBids = std::get<luxir::api::ColStr>(facet.bucket_ids->kind);
  ASSERT_EQ(3, facetBids.v.size());
  std::map<std::string, int64_t> facetCounts;
  for (size_t i = 0; i < facetBids.v.size(); i++) {
    facetCounts[std::string(facetBids.v[i])] = facet.counts.at(i);
  }
  EXPECT_EQ(1, facetCounts["blue"]);
  EXPECT_EQ(1, facetCounts["brown"]);
  EXPECT_EQ(1, facetCounts["red"]);
}

TEST_F(SearchEngineTest, constantScoreWrapperSetsScore) {
  CollectionHelper helper;
  helper.index(flatdoc("foo_w", "how now brown cow", "foo_i", 17, "color_s", "red"), UpdateMessage::COMMIT);
  helper.index(flatdoc("foo_w", "charlie brown", "foo_i", 23, "color_s", "blue"), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("foo_w", "brown", "foo_i", 5, "color_s", "brown"), UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  // The prepared path must not disturb the constant score: the test seam
  // wraps the root, so this runs ForcePrepare(ConstantScore(match)).  (The
  // reverse composition, ConstantScore over a preparing child, is covered at
  // the engine level in ScorerCostTest.)
  req->testForcePrepare = true;
  req->collection("main");

  auto& cur = req->topDocs("constant").withStats().fields({"foo_i", "color_s"});
  cur.rawQuery() = qb::constantScore(cur.mr(), qb::match(cur.mr(), "foo_w", "brown"), 7.5f);
  cur.facet("colors", "color_s").limit(-1);

  req->execute();
  ASSERT_EQ(1, req->responses.size()) << req->toString();
  ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();

  const auto& docs = *req->docList("constant");
  ASSERT_EQ(3, docs.found.value_or(0));

  const auto& foo = std::get<luxir::api::ColInt>(docs.columns.at("foo_i").kind).v;
  ASSERT_EQ(3, foo.size());
  std::map<int64_t, bool> seenFoo;
  for (size_t i = 0; i < foo.size(); i++) {
    seenFoo[foo[i]] = true;
  }
  EXPECT_TRUE(seenFoo[5]);
  EXPECT_TRUE(seenFoo[17]);
  EXPECT_TRUE(seenFoo[23]);

  const auto& scores = std::get<luxir::api::ColFloat>(docs.columns.at("_score_").kind).v;
  ASSERT_EQ(3, scores.size());
  for (size_t i = 0; i < scores.size(); i++) {
    EXPECT_FLOAT_EQ(7.5f, scores[i]);
  }

  const auto& facetResult = std::get<luxir::api::FacetResult>(docs.ops.at("colors")->kind);
  const auto& facetBids = std::get<luxir::api::ColStr>(facetResult.bucket_ids->kind);
  ASSERT_EQ(3, facetBids.v.size());
  std::map<std::string, int64_t> facetCounts;
  for (size_t i = 0; i < facetBids.v.size(); i++) {
    facetCounts[std::string(facetBids.v[i])] = facetResult.counts.at(i);
  }
  EXPECT_EQ(1, facetCounts["blue"]);
  EXPECT_EQ(1, facetCounts["brown"]);
  EXPECT_EQ(1, facetCounts["red"]);
}

TEST_F(SearchEngineTest, opNameCharset) {
  CollectionHelper helper;
  helper.index(flatdoc("foo_w", "hello"), UpdateMessage::COMMIT);

  {  // unusual but legal name
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs("My-Op_2").matchQuery("foo_w", "hello");
    req->execute();
    ASSERT_EQ(1, req->responses.size()) << req->toString();
    ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
  }
  {  // path-unsafe op name is rejected with the teaching message
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs("bad.name!").matchQuery("foo_w", "hello");
    ExpectLog quiet("Search request rejected");
    req->execute();
    ASSERT_FALSE(req->responses.empty());
    EXPECT_NE(req->errorMsg().find("restricted to"), std::string::npos) << req->errorMsg();
  }
}

TEST_F(SearchEngineTest, jsonRoutedFilterExecutes) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "a", "brand_s", "acme"),
    flatdoc("id", "b", "brand_s", "globex"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(
      R"({"limit":0,"count_limit":-1,"filter":[{"query":"brand_s:acme","except_ops":["brands"]}],"ops":{"brands":{"field_facet":{"field":"brand_s","limit":-1}}}})",
      req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->getMatchCount());
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"globex", 1}}),
            resultFacetMap(*req, "q", "brands"));
}

TEST_F(SearchEngineTest, opDomainsImplementInheritedAndResetFrames) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "main_s", "yes", "brand_s", "acme",
            "color_s", "red", "stock_s", "yes", "price_i", 10),
    flatdoc("id", "2", "main_s", "yes", "brand_s", "acme",
            "color_s", "blue", "stock_s", "no", "price_i", 20),
    flatdoc("id", "3", "main_s", "yes", "brand_s", "beta",
            "color_s", "red", "stock_s", "yes", "price_i", 30),
    flatdoc("id", "4", "main_s", "no", "brand_s", "beta",
            "color_s", "blue", "stock_s", "yes", "price_i", 40),
    flatdoc("id", "5", "main_s", "no", "brand_s", "gamma",
            "color_s", "red", "stock_s", "no", "price_i", 50),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"json({"ops":{
    "q":{"top_docs":{"query":"main_s:yes","filter":["brand_s:acme"],
      "limit":0,"count_limit":-1,"ops":{
        "default":{"field_facet":{"field":"color_s","limit":-1}},
        "local":{"field_facet":{"field":"brand_s","limit":-1},
          "domain":{"filter":["color_s:red"]}},
        "reset":{"field_facet":{"field":"brand_s","limit":-1},
          "domain":{"query":"stock_s:yes"}},
        "reset_g":{"field_facet":{"field":"brand_s","limit":-1},
          "domain":{"query":"stock_s:yes","filter":["color_s:red"]}},
        "reset_apply":{"field_facet":{"field":"brand_s","limit":-1},
          "domain":{"query":"stock_s:yes","apply_parent_filters":true}},
        "sum":{"expr_op":"sum(price_i)",
          "domain":{"query":"stock_s:yes","filter":["color_s:red"]}}
      }}},
    "root_reset":{"field_facet":{"field":"brand_s","limit":-1},
      "domain":{"query":"stock_s:yes"}}
  }})json", req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->getMatchCount());
  EXPECT_EQ((std::map<std::string, int64_t>{{"blue", 1}, {"red", 1}}),
            resultFacetMap(*req, "q", "default"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}}),
            resultFacetMap(*req, "q", "local"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 2}}),
            resultFacetMap(*req, "q", "reset"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 1}}),
            resultFacetMap(*req, "q", "reset_g"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}}),
            resultFacetMap(*req, "q", "reset_apply"));
  ASSERT_NE(req->docList("q"), nullptr);
  EXPECT_EQ(40, req->docList("q")->ops.at("sum")->asInt());
  const auto* rootValue = req->responses[0]->proto.ops.find("root_reset");
  ASSERT_NE(rootValue, nullptr);
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 2}}),
            facetMap(std::get<api::FacetResult>((*rootValue)->kind)));
}

TEST_F(SearchEngineTest, resetDomainEqualsIndependentMainQuery) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "main_s", "yes", "brand_s", "acme",
            "stock_s", "yes"),
    flatdoc("id", "2", "main_s", "yes", "brand_s", "acme",
            "stock_s", "no"),
    flatdoc("id", "3", "main_s", "no", "brand_s", "beta",
            "stock_s", "yes"),
  }, UpdateMessage::COMMIT);

  auto overridden = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"query":"main_s:yes","filter":["brand_s:acme"],
    "limit":0,"ops":{"f":{"field_facet":{"field":"brand_s","limit":-1},
      "domain":{"query":"stock_s:yes"}}}})",
      overridden->rawRequest(), overridden->mr);
  overridden->collection("main");
  overridden->execute();
  ASSERT_TRUE(overridden->ok()) << overridden->errorMsg();

  auto independent = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"query":"stock_s:yes","limit":0,
    "ops":{"f":{"field_facet":{"field":"brand_s","limit":-1}}}})",
      independent->rawRequest(), independent->mr);
  independent->collection("main");
  independent->execute();
  ASSERT_TRUE(independent->ok()) << independent->errorMsg();
  EXPECT_EQ(resultFacetMap(*independent, "q", "f"),
            resultFacetMap(*overridden, "q", "f"));
}

TEST_F(SearchEngineTest, selectedComposesWithEveryDomainFrame) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "main_s", "yes", "brand_s", "acme",
            "color_s", "red", "stock_s", "yes"),
    flatdoc("id", "2", "main_s", "yes", "brand_s", "acme",
            "color_s", "blue", "stock_s", "no"),
    flatdoc("id", "3", "main_s", "yes", "brand_s", "beta",
            "color_s", "red", "stock_s", "yes"),
    flatdoc("id", "4", "main_s", "no", "brand_s", "beta",
            "color_s", "blue", "stock_s", "yes"),
  }, UpdateMessage::COMMIT);

  auto run = [&](std::string_view domain) {
    auto req = localReq(luxirNode->getSearchEngine());
    std::string json = R"({"query":"main_s:yes","filter":["stock_s:yes"],
      "limit":0,"count_limit":-1,"ops":{"brands":{"field_facet":{
        "field":"brand_s","limit":-1,"selected":["acme"]})";
    json += domain;
    json += "}}}";
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1, req->getMatchCount());
    return resultFacetMap(*req, "q", "brands");
  };

  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 1}}),
            run(""));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 1}}),
            run(R"(,"domain":{"filter":["color_s:red"]})"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 2}, {"beta", 1}}),
            run(R"(,"domain":{"query":"main_s:yes"})"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 1}}),
            run(R"(,"domain":{"query":"main_s:yes","apply_parent_filters":true})"));
}

TEST_F(SearchEngineTest, resetDomainHandlesSegmentWithNoMatches) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "brand_s", "acme", "stock_s", "yes"),
               UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "2", "brand_s", "beta", "stock_s", "no"),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  parseQueryRequest(R"({"limit":0,"ops":{"f":{"field_facet":{
    "field":"brand_s","limit":-1},"domain":{"query":"stock_s:yes"}}}})",
      req->rawRequest(), req->mr);
  req->collection("main");
  req->execute(false);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}}),
            resultFacetMap(*req, "q", "f"));
}

TEST_F(SearchEngineTest, routedFiltersServeSidewaysFacetsStatsAndDefault) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "color_s", "red",
            "tags_ss", vecs("x", "y"), "price_i", 10),
    flatdoc("id", "2", "brand_s", "acme", "color_s", "blue",
            "tags_ss", vecs("y"), "price_i", 20),
    flatdoc("id", "3", "brand_s", "beta", "color_s", "red",
            "tags_ss", vecs("x"), "price_i", 30),
    flatdoc("id", "4", "brand_s", "beta", "color_s", "blue",
            "tags_ss", vecs("z"), "price_i", 40),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery()
      .countLimit().fields({"id"}).limit(-1);
  top.facet("brands", "brand_s").limit(-1);
  top.facet("brands_copy", "brand_s").limit(-1);
  top.facet("colors", "color_s").limit(-1);
  top.facet("default_tags", "tags_ss").limit(-1);
  top.sum("price", "price_i");
  top.filter(
      qb::match(top.mr(), "brand_s", "acme"),
      {"brands", "brands_copy", "price"});
  top.filter(qb::match(top.mr(), "color_s", "red"), {"colors"});
  req->execute();

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->getMatchCount());
  EXPECT_EQ((std::vector<std::string>{"1"}), resultIds(*req, "q"));
  const std::map<std::string, int64_t> brands{{"acme", 1}, {"beta", 1}};
  EXPECT_EQ(brands, resultFacetMap(*req, "q", "brands"));
  EXPECT_EQ(brands, resultFacetMap(*req, "q", "brands_copy"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"blue", 1}, {"red", 1}}),
            resultFacetMap(*req, "q", "colors"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"x", 1}, {"y", 1}}),
            resultFacetMap(*req, "q", "default_tags"));
  ASSERT_NE(req->docList("q"), nullptr);
  EXPECT_EQ(40, req->docList("q")->ops.at("price")->asInt());
}

TEST_F(SearchEngineTest, routedMultiValueFilterComposesWithAnyOfQuery) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme", "tags_ss", vecs("x", "y")),
    flatdoc("id", "2", "brand_s", "acme", "tags_ss", vecs("y")),
    flatdoc("id", "3", "brand_s", "beta", "tags_ss", vecs("x", "z")),
  }, UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->testForcePrepare = true;
  auto& top = req->collection("main").topDocs("q").allQuery()
      .countLimit().limit(0);
  top.facet("tags", "tags_ss").limit(-1);
  top.filter(stringAnyOfQuery(top.mr(), "brand_s", {"acme"}));
  top.filter(qb::match(top.mr(), "tags_ss", "x"), {"tags"});
  req->execute();

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, req->getMatchCount());
  EXPECT_EQ((std::map<std::string, int64_t>{{"x", 1}, {"y", 2}}),
            resultFacetMap(*req, "q", "tags"));
}

TEST_F(SearchEngineTest, domainDrivenMembershipPollsCancellation) {
  CollectionHelper h;
  CollectionHelper::UpdateBuilder update;
  for (int32_t i = 0; i < 1024; i++) update.add(flatdoc("body_w", "a"));
  ASSERT_TRUE(h.submit(update.commit()).success);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments().front();
  MemPool pool;
  Query::Context context(pool, *reader);
  AllQuery all;
  auto* supplier = all.createWeight(context, 0)->scorerSupplier(pool, segment);
  ASSERT_NE(nullptr, supplier);
  std::vector<int32_t> docs;
  RAMBitDocSet bits(segment.maxDoc());
  for (int32_t doc = 0; doc < 512; doc++) {
    docs.push_back(doc);
    bits.mutableBits().set(doc);
  }
  ArrDocSet array(std::move(docs));
  std::stop_source stop;
  RequestControl control;
  control.setStopToken(stop.get_token());
  stop.request_stop();
  ReadFrameBinding binding({nullptr, &control});
  for (DocSet* domain : std::array<DocSet*, 2>{&array, &bits}) {
    ASSERT_LT(domain->card(), supplier->cost());
    EXPECT_THROW(QueryPrep::materialize(supplier, pool, segment, domain,
                     QueryPrep::MaterializeMode::DOMAIN_DRIVEN), RequestInterrupted);
  }
}

TEST_F(SearchEngineTest, routedFiltersSupportExpressionSort) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "body_w", "common", "brand_s", "acme",
            "color_s", "red", "price_i", 30),
    flatdoc("id", "2", "body_w", "common", "brand_s", "acme",
            "color_s", "red", "price_i", 10),
    flatdoc("id", "3", "body_w", "common", "brand_s", "beta",
            "color_s", "red", "price_i", 20),
    flatdoc("id", "4", "body_w", "common", "brand_s", "beta",
            "color_s", "blue", "price_i", 5),
  }, UpdateMessage::COMMIT);

  SearchOverridesGuard guard(DomainVariantPlan::forcedOfferForTests);
  DomainVariantPlan::forcedOfferForTests =
      DomainVariantPlan::Offer::SHARED_M;
  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q")
      .matchQuery("body_w", "common").countLimit().fields({"id"}).limit(-1);
  top.facet("brands", "brand_s").limit(-1);
  top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
  top.filter(qb::match(top.mr(), "color_s", "red"));
  qb::sort(top, "add(price_i,0)", qb::ASC);
  req->execute();

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->getMatchCount());
  EXPECT_EQ((std::vector<std::string>{"2", "1"}), resultIds(*req, "q"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 2}, {"beta", 1}}),
            resultFacetMap(*req, "q", "brands"));
}

TEST_F(SearchEngineTest, routedDomainProductionOffersAgree) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "body_w", "common", "brand_s", "acme",
            "color_s", "red"),
    flatdoc("id", "2", "body_w", "common", "brand_s", "acme",
            "color_s", "blue"),
    flatdoc("id", "3", "body_w", "common", "brand_s", "beta",
            "color_s", "red"),
    flatdoc("id", "4", "body_w", "other", "brand_s", "beta",
            "color_s", "blue"),
  }, UpdateMessage::COMMIT);

  SearchOverridesGuard guard(DomainVariantPlan::forcedOfferForTests);
  for (auto offer : {
           DomainVariantPlan::Offer::IDENTITY,
           DomainVariantPlan::Offer::SHARED_M,
           DomainVariantPlan::Offer::INDEPENDENT}) {
    DomainVariantPlan::forcedOfferForTests = offer;
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection("main").topDocs("q")
        .allQuery().countLimit().limit(0);
    top.facet("brands", "brand_s").limit(-1);
    top.facet("colors", "color_s").limit(-1);
    top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
    top.filter(qb::match(top.mr(), "color_s", "red"), {"colors"});
    req->execute();

    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1, req->getMatchCount());
    EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 1}}),
              resultFacetMap(*req, "q", "brands"));
    EXPECT_EQ((std::map<std::string, int64_t>{{"blue", 1}, {"red", 1}}),
              resultFacetMap(*req, "q", "colors"));
  }
}

TEST_F(SearchEngineTest, routedVariableQueryOffersAgreeAcrossRepresentations) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  std::map<std::string, int64_t> expectedBrands;
  std::map<std::string, int64_t> expectedColors;
  int64_t expectedDefault = 0;
  for (int32_t doc = 0; doc < 512; doc++) {
    bool base = doc < 480 && doc != 33;
    bool main = doc % 5 != 0;
    bool sparse = doc % 32 == 1;
    bool dense = doc % 4 != 3;
    std::string brand = sparse ? "acme" : "beta";
    std::string color = dense ? "red" : "blue";
    docs.push_back(flatdoc(
        "id", std::to_string(doc), "scope_s", doc < 480 ? "keep" : "drop",
        "body_w", main ? "common" : "other",
        "brand_s", brand, "color_s", color));
    if (!base || !main) continue;
    if (sparse && dense) expectedDefault++;
    if (dense) expectedBrands[brand]++;
    if (sparse) expectedColors[color]++;
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("33", UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(DomainVariantPlan::forcedOfferForTests);
  for (auto offer : {
           DomainVariantPlan::Offer::SHARED_M,
           DomainVariantPlan::Offer::INDEPENDENT}) {
    DomainVariantPlan::forcedOfferForTests = offer;
    auto req = localReq(luxirNode->getSearchEngine());
    auto& outer = req->collection("main").topDocs("outer")
        .allQuery().limit(0);
    outer.matchFilter("scope_s", "keep");
    auto& top = outer.topDocs("q").matchQuery("body_w", "common")
        .countLimit().limit(3);
    top.facet("brands", "brand_s").limit(-1);
    top.facet("colors", "color_s").limit(-1);
    top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
    top.filter(qb::match(top.mr(), "color_s", "red"), {"colors"});
    req->execute();

    ASSERT_TRUE(req->ok()) << req->errorMsg();
    const auto* outerDocs = req->docList("outer");
    ASSERT_NE(outerDocs, nullptr);
    const auto* topValue = outerDocs->ops.find("q");
    ASSERT_NE(topValue, nullptr);
    const auto* topDocs = (*topValue)->docList();
    ASSERT_NE(topDocs, nullptr);
    ASSERT_TRUE(topDocs->found.has_value());
    EXPECT_EQ(expectedDefault, *topDocs->found);
    EXPECT_EQ(expectedBrands, resultFacetMap(*topDocs, "brands"));
    EXPECT_EQ(expectedColors, resultFacetMap(*topDocs, "colors"));
  }
}

TEST_F(SearchEngineTest, routedSharedBitSetIsFrozenForSiblingConsumers) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 512; doc++) {
    docs.push_back(flatdoc(
        "id", std::to_string(doc), "body_w", "common",
        "brand_s", (doc & 1) == 0 ? "acme" : "beta",
        "color_s", doc % 4 == 3 ? "blue" : "red"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(DomainVariantPlan::forcedOfferForTests);
  DomainVariantPlan::forcedOfferForTests =
      DomainVariantPlan::Offer::SHARED_M;
  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q")
      .matchQuery("body_w", "common").countLimit().limit(0);
  top.facet("brands_a", "brand_s").limit(-1);
  top.facet("brands_b", "brand_s").limit(-1);
  top.facet("colors", "color_s").limit(-1);
  top.filter(
      qb::match(top.mr(), "brand_s", "acme"),
      {"brands_a", "brands_b"});
  top.filter(qb::match(top.mr(), "color_s", "red"), {"colors"});
  req->execute();

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(256, req->getMatchCount());
  const std::map<std::string, int64_t> brands{
      {"acme", 256}, {"beta", 128}};
  EXPECT_EQ(brands, resultFacetMap(*req, "q", "brands_a"));
  EXPECT_EQ(brands, resultFacetMap(*req, "q", "brands_b"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"red", 256}}),
            resultFacetMap(*req, "q", "colors"));
}

TEST_F(SearchEngineTest, selectedFacetsAgreeWithSharedMatchCapture) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  std::mt19937 random(0x51ec7ed);
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 128; doc++) {
      std::string body = "filler";
      if (doc < 16 || random() % 2 == 0) body += " alpha";
      if (doc < 16 || random() % 3 == 0) body += " beta";
      if (random() % 3 == 0) body += " alpha filler";
      docs.push_back(flatdoc("id", std::to_string(segment * 128 + doc),
          "body_w", body, "brand_s", random() % 2 == 0 ? "acme" : "beta",
          "color_s", random() % 2 == 0 ? "red" : "blue", "price_i", (int32_t)(random() % 32)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("0", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("145", UpdateMessage::COMMIT).success);
  ASSERT_EQ(3u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  SearchOverridesGuard guard(DomainVariantPlan::forcedOfferForTests,
                             DomainVariantPlan::disableSharedMatchMaterializationForTests);
  std::atomic<int> captures = 0;
  auto cleaner = scope_guard([] { Signal::unlisten("searchTopDocsCapturePlanned"); });
  Signal::listen("searchTopDocsCapturePlanned", [&](void*, void*, void*) -> void* {
    captures++;
    return nullptr;
  });
  for (const char* query : {"body_w:(alpha OR beta)", "body_w:(+alpha +beta)", "body_w:alpha"}) {
    SCOPED_TRACE(query);
    for (bool twoSelections : {false, true}) {
      for (auto [limit, fieldSort] : std::array{std::pair{7, false}, std::pair{7, true}, std::pair{0, false}}) {
        SCOPED_TRACE(::testing::Message() << "limit=" << limit << " fieldSort=" << fieldSort
                                         << " twoSelections=" << twoSelections);
        auto run = [&](bool capture, bool natural = false) {
          DomainVariantPlan::forcedOfferForTests = natural ? std::nullopt
              : std::optional{DomainVariantPlan::Offer::SHARED_M};
          DomainVariantPlan::disableSharedMatchMaterializationForTests = capture;
          captures = 0;
          TaskSpawnCounter spawns;
          auto req = localReq(luxirNode->getSearchEngine());
          auto& top = req->collection("main").topDocs("q").exprQuery(query)
              .countLimit().fields({"id"}).limit(limit);
          if (fieldSort) qb::sort(top, "price_i", qb::ASC);
          if (limit > 0 && !fieldSort) top.getScores();
          selectFacetValue(top.facet("brands", "brand_s").limit(-1), "acme");
          auto& colors = top.facet("colors", "color_s").limit(-1);
          if (twoSelections) selectFacetValue(colors, "red");
          req->execute(natural ? -1 : -2);
          if (natural) {
            EXPECT_GT(spawns.count(), 0);
          } else {
            EXPECT_EQ(capture ? 3 : 0, captures.load());
          }
          return req;
        };
        auto captured = run(true);
        ASSERT_TRUE(captured->ok()) << captured->errorMsg();
        for (bool natural : {false, true}) {
          auto actual = run(false, natural);
          ASSERT_TRUE(actual->ok()) << actual->errorMsg();
          EXPECT_EQ(captured->getMatchCount(), actual->getMatchCount());
          EXPECT_EQ(resultIds(*captured, "q"), resultIds(*actual, "q"));
          expectBitIdenticalScoreMap(resultScoreMap(*captured, "q"), resultScoreMap(*actual, "q"));
          for (const char* facet : {"brands", "colors"}) {
            EXPECT_EQ(resultFacetMap(*captured, "q", facet), resultFacetMap(*actual, "q", facet));
          }
        }
      }
    }
  }
}

TEST_F(SearchEngineTest, sharedMatchesUseEstimatedYield) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int doc = 0; doc < 1024; doc++) {
    const char* body = doc < 31 ? "alpha" : doc == 31 ? "alpha beta"
        : doc < 63 ? "beta" : "filler";
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", body,
        "brand_s", doc % 2 == 0 ? "beta" : "acme"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  SearchOverridesGuard guard(DomainVariantPlan::forcedOfferForTests);
  DomainVariantPlan::forcedOfferForTests = DomainVariantPlan::Offer::SHARED_M;
  int captures = 0;
  auto cleaner = scope_guard([] { Signal::unlisten("searchTopDocsCapturePlanned"); });
  Signal::listen("searchTopDocsCapturePlanned", [&](void*, void*, void*) -> void* {
    captures++;
    return nullptr;
  });
  auto run = [&](std::string_view query, int64_t expected) {
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection("main").topDocs("q").exprQuery(query).countLimit().limit(7);
    selectFacetValue(top.facet("brands", "brand_s").limit(-1), "acme");
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(expected, req->getMatchCount());
  };
  run("body_w:(alpha OR beta)", 31);
  EXPECT_EQ(0, captures);
  // Each term has df 32, but the conjunction estimates one match out of 1024.
  run("body_w:(+alpha +beta)", 1);
  EXPECT_EQ(1, captures);
}

// A filter cached by another request once a list has planned to capture its matches.
TEST_F(SearchEngineTest, capturedMatchesSurviveALateCacheFill) {
  CollectionHelper helper;
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .maxEntryBytes = 1 << 20, .minSegmentDocs = 0, .maxMetadataBytes = 1 << 20});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 16; doc++) {
    docs.push_back(flatdoc("id", std::to_string(doc), "keep_s", doc % 4 == 0 ? "no" : "yes",
        "color_s", doc % 2 == 0 ? "red" : "blue"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(DomainVariantPlan::disableSharedMatchMaterializationForTests);
  DomainVariantPlan::disableSharedMatchMaterializationForTests = true;

  auto run = [&](bool twoDomains) {
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection("main").topDocs("q").countLimit().limit(0);
    top.rawQuery() = qb::boolean(top.mr(), {}, {}, {}, {qb::match(top.mr(), "keep_s", "yes")});
    top.facet("colors", "color_s").limit(-1);
    if (twoDomains) {
      auto& domain = top.facet("reds", "color_s").limit(-1).rawOp().domain.emplace();
      qb::setSpan(domain.filter, top.mr(), std::vector{qb::match(top.mr(), "color_s", "red")});
    }
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(12, req->getMatchCount());
    EXPECT_EQ((std::map<std::string, int64_t>{{"blue", 8}, {"red", 4}}), resultFacetMap(*req, "q", "colors"));
    if (twoDomains) {
      EXPECT_EQ((std::map<std::string, int64_t>{{"red", 4}}), resultFacetMap(*req, "q", "reds"));
    }
  };
  // Built once, then without room until the capture is planned.
  for (int i = 0; i < 3; i++) run(false);
  cache->resize(1);
  ASSERT_EQ(0u, cache->bytesUsed());
  int captures = 0;
  auto cleaner = scope_guard([] { Signal::unlisten("searchTopDocsCapturePlanned"); });
  Signal::listen("searchTopDocsCapturePlanned", [&](void*, void*, void*) -> void* {
    captures++;
    cache->resize(64 << 20);
    std::thread([&] { for (int i = 0; i < 100 && cache->bytesUsed() == 0; i++) run(false); }).join();
    EXPECT_GT(cache->bytesUsed(), 0u);
    return nullptr;
  });
  run(true);
  EXPECT_EQ(1, captures);
}

TEST_F(SearchEngineTest, routedNestedTopDocsRespectsInheritedLiveDomain) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "scope_s", "keep", "brand_s", "acme",
            "color_s", "red"),
    flatdoc("id", "2", "scope_s", "keep", "brand_s", "beta",
            "color_s", "red"),
    flatdoc("id", "3", "scope_s", "drop", "brand_s", "acme",
            "color_s", "red"),
    flatdoc("id", "4", "scope_s", "keep", "brand_s", "beta",
            "color_s", "blue"),
  }, UpdateMessage::COMMIT);
  ASSERT_TRUE(helper.deleteById("4", UpdateMessage::COMMIT).success);

  auto req = localReq(luxirNode->getSearchEngine());
  auto& outer = req->collection("main").topDocs("outer")
      .allQuery().limit(0);
  outer.matchFilter("scope_s", "keep");
  auto& inner = outer.topDocs("inner").allQuery().countLimit().limit(0);
  inner.facet("brands", "brand_s").limit(-1);
  inner.filter(qb::match(inner.mr(), "brand_s", "acme"), {"brands"});
  inner.filter(qb::match(inner.mr(), "color_s", "red"));
  req->execute();

  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto* outerDocs = req->docList("outer");
  ASSERT_NE(outerDocs, nullptr);
  const auto* innerValue = outerDocs->ops.find("inner");
  ASSERT_NE(innerValue, nullptr);
  const auto* innerDocs = (*innerValue)->docList();
  ASSERT_NE(innerDocs, nullptr);
  ASSERT_TRUE(innerDocs->found.has_value());
  EXPECT_EQ(1, *innerDocs->found);
  EXPECT_EQ((std::map<std::string, int64_t>{{"acme", 1}, {"beta", 1}}),
            resultFacetMap(*innerDocs, "brands"));
}

TEST_F(SearchEngineTest, routedDomainArtifactsUseRequestMemoryBreaker) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "term reads reach a 1 byte limit first";
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "brand_s", "acme"),
    flatdoc("id", "2", "brand_s", "beta"),
  }, UpdateMessage::COMMIT);

  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  forcedRequestMemoryMaxBytes = 1;
  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(0);
  top.facet("brands", "brand_s").limit(-1);
  top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
  ExpectLog quiet("Search request rejected");
  req->execute();
  EXPECT_NE(req->errorMsg().find("request memory breaker 'domain variants'"),
            std::string::npos)
      << req->errorMsg();
}

TEST_F(SearchEngineTest, routedFiltersReuseFilterCacheArtifacts) {
  CollectionHelper helper;
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .minSegmentDocs = 0,
      .admissionThreshold = 1,
  });
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 64; doc++) {
    docs.push_back(flatdoc(
        "id", std::to_string(doc),
        "brand_s", (doc & 1) == 0 ? "acme" : "beta",
        "color_s", doc % 4 < 2 ? "red" : "blue"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto run = [&]() {
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection("main").topDocs("q")
        .allQuery().countLimit().limit(0);
    top.facet("brands", "brand_s").limit(-1);
    top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
    top.filter(qb::match(top.mr(), "color_s", "red"));
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(16, req->getMatchCount());
  };
  run();
  uint64_t hits = cache->counters().hits;
  run();
  EXPECT_GT(cache->counters().hits, hits);
}

TEST_F(SearchEngineTest, routedFilterVariantCapIsPerRequest) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "brand_s", "acme"),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main");
  for (size_t parent = 0; parent < 2; parent++) {
    auto& top = req->topDocs("q" + std::to_string(parent))
        .allQuery().limit(0);
    size_t variants = parent == 0 ? 33 : 32;
    for (size_t i = 0; i < variants; i++) {
      std::string op = "f" + std::to_string(parent) + "_" + std::to_string(i);
      top.facet(op, "brand_s").limit(-1);
      std::array<std::string, 1> except{op};
      appendRoutedFilter(top, qb::all(), except);
    }
  }
  ExpectLog quiet("Search request rejected");
  req->execute();
  EXPECT_NE(req->errorMsg().find("op '"), std::string::npos)
      << req->errorMsg();
  EXPECT_NE(req->errorMsg().find("routed filter variant cap 64 exceeded"), std::string::npos)
      << req->errorMsg();
}

TEST_F(SearchEngineTest, randomRoutedFiltersMatchExactOracle) {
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
            model.size() == 13 ? UpdateMessage::COMMIT
                               : UpdateMessage::NO_COMMIT);
      }
    }
  }
  helper.commit();

  struct FilterModel {
    int field;
    int value;
    std::set<std::string> except;
  };
  enum class DomainKind : uint8_t {
    NONE,
    EXTRA_FILTER,
    RESET,
    RESET_APPLY,
  };
  struct DomainModel {
    DomainKind kind;
    int field;
    int value;
  };
  std::mt19937 random(0x5eed1234);
  const std::array<std::string, 4> opNames{
      "facet0", "facet1", "facet2", "facet3"};
  for (int iteration = 0; iteration < 100; iteration++) {
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection("main").topDocs("q").allQuery()
        .countLimit().limit(0);
    std::array<DomainModel, 4> domains;
    for (size_t op = 0; op < opNames.size(); op++) {
      auto& facet = top.facet(
          opNames[op], "f" + std::to_string(op % 3) + "_s").limit(-1);
      auto& domain = domains[op];
      domain.kind = (DomainKind) (random() % 4);
      domain.field = (int) (random() % 3);
      domain.value = (int) (random() % 3);
      auto predicate = qb::match(
          top.mr(), "f" + std::to_string(domain.field) + "_s",
          "v" + std::to_string(domain.value));
      if (domain.kind == DomainKind::EXTRA_FILTER) {
        appendDomainFilter(facet, predicate);
      } else if (domain.kind == DomainKind::RESET
                 || domain.kind == DomainKind::RESET_APPLY) {
        setResetDomain(
            facet, predicate, domain.kind == DomainKind::RESET_APPLY);
      }
    }

    std::vector<FilterModel> filters;
    int filterCount = 1 + (int) (random() % 5);
    for (int filter = 0; filter < filterCount; filter++) {
      FilterModel modelFilter{
          .field = (int) (random() % 3),
          .value = (int) (random() % 3),
          .except = {},
      };
      for (const auto& op : opNames) {
        if ((random() & 3U) == 0) modelFilter.except.insert(op);
      }
      if (filter == 0) modelFilter.except.insert(opNames[0]);
      std::vector<std::string> except(
          modelFilter.except.begin(), modelFilter.except.end());
      appendRoutedFilter(
          top,
          qb::match(
              top.mr(), "f" + std::to_string(modelFilter.field) + "_s",
              "v" + std::to_string(modelFilter.value)),
          except);
      filters.push_back(std::move(modelFilter));
    }

    req->execute((random() & 1U) != 0);
    ASSERT_TRUE(req->ok()) << "iteration=" << iteration << " "
                           << req->errorMsg();

    auto matchesFilters = [&](const ModelDoc& doc, std::string_view op) {
      for (const auto& filter : filters) {
        if (filter.except.contains(std::string(op))) continue;
        if (doc.values[(size_t) filter.field] != filter.value) return false;
      }
      return true;
    };
    int64_t defaultCount = 0;
    for (const auto& doc : model) {
      defaultCount += matchesFilters(doc, "");
    }
    EXPECT_EQ(defaultCount, req->getMatchCount()) << "iteration=" << iteration;
    for (size_t op = 0; op < opNames.size(); op++) {
      std::map<std::string, int64_t> expected;
      for (const auto& doc : model) {
        const auto& domain = domains[op];
        bool reset = domain.kind == DomainKind::RESET
            || domain.kind == DomainKind::RESET_APPLY;
        if (reset
            && doc.values[(size_t) domain.field] != domain.value) {
          continue;
        }
        bool applyParent = !reset
            || domain.kind == DomainKind::RESET_APPLY;
        if (applyParent && !matchesFilters(doc, opNames[op])) continue;
        if (domain.kind == DomainKind::EXTRA_FILTER
            && doc.values[(size_t) domain.field] != domain.value) {
          continue;
        }
        expected["v" + std::to_string(doc.values[op % 3])]++;
      }
      EXPECT_EQ(expected, resultFacetMap(*req, "q", opNames[op]))
          << "iteration=" << iteration << " op=" << opNames[op];
    }
  }
}

TEST_F(SearchEngineTest, protobufRoutedFilterValidation) {
  CollectionHelper helper;
  helper.index(flatdoc("brand_s", "acme"), UpdateMessage::COMMIT);

  auto routeError = [&](std::initializer_list<std::string_view> exceptOps) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q").allQuery();
    top.facet("brands", "brand_s");
    top.filter(qb::match(top.mr(), "brand_s", "acme"), exceptOps);
    ExpectLog quiet("Search request rejected");
    req->execute();
    return req->errorMsg();
  };

  std::string unknown = routeError({"missing"});
  EXPECT_NE(std::string::npos, unknown.find("unknown sibling op key 'missing'"))
      << unknown;
  std::string duplicate = routeError({"brands", "brands"});
  EXPECT_NE(std::string::npos, duplicate.find("duplicate op key 'brands'"))
      << duplicate;
  std::string deep = routeError({"brands/deeper"});
  EXPECT_NE(std::string::npos, deep.find("deeper paths are reserved")) << deep;

  auto missingQuery = localReq(luxirNode->getSearchEngine());
  missingQuery->collection("main");
  auto& top = missingQuery->topDocs("q").allQuery();
  auto& topProto = std::get<api::TopDocs>(top.rawOp().kind);
  api::build::allocArray(topProto.filter, 1, top.mr());
  ExpectLog quiet("Search request rejected");
  missingQuery->execute();
  EXPECT_NE(std::string::npos,
            missingQuery->errorMsg().find("top_docs.filter[0].query requires a query kind"))
      << missingQuery->errorMsg();
}

TEST_F(SearchEngineTest, opDomainValidationIsParseTime) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "brand_s", "acme", "price_i", 10),
               UpdateMessage::COMMIT);

  auto expectError = [&](std::string_view json, std::string_view expected) {
    auto req = localReq(luxirNode->getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    ExpectLog quiet("Search request rejected");
    req->execute();
    EXPECT_NE(std::string::npos, req->errorMsg().find(expected))
        << req->errorMsg();
  };

  expectError(R"({"limit":0,"ops":{"f":{"field_facet":{
    "field":"brand_s"},"domain":{"apply_parent_filters":false}}}})",
      "apply_parent_filters requires domain.query");
  expectError(R"json({"limit":0,"ops":{"outer":{"field_facet":{
    "field":"brand_s","ops":{"inner":{"expr_op":"sum(price_i)",
      "domain":{"apply_parent_filters":false}}}}}}})json",
      "apply_parent_filters requires domain.query");
  expectError(R"json({"ops":{"f":{"fusion":{
    "sources":{"s":{"query":{"all":true}}},"rrf":{},
    "ops":{"x":{"expr_op":"sum(price_i)",
      "domain":{"query":{"all":true}}}}}}}})json",
      "domain is not supported under Fusion.ops");

  auto missing = localReq(luxirNode->getSearchEngine());
  auto& facet = missing->collection("main").topDocs("q").allQuery()
      .facet("f", "brand_s");
  auto& domain = facet.rawOp().domain.emplace();
  api::build::allocArray(domain.filter, 1, missing->mr);
  ExpectLog quiet("Search request rejected");
  missing->execute();
  EXPECT_NE(std::string::npos,
            missing->errorMsg().find("domain.filter[0] requires a query kind"))
      << missing->errorMsg();
}

TEST_F(SearchEngineTest, resetAndLocalDomainsShareRequestVariantCap) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "brand_s", "acme"),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(0);
  for (int i = 0; i < 65; i++) {
    auto& facet = top.facet("f" + std::to_string(i), "brand_s");
    auto query = qb::match(
        top.mr(), "brand_s", "v" + std::to_string(i));
    if ((i & 1) == 0) {
      setResetDomain(facet, query);
    } else {
      appendDomainFilter(facet, query);
    }
  }
  ExpectLog quiet("Search request rejected");
  req->execute();
  EXPECT_NE(std::string::npos,
            req->errorMsg().find("domain variant cap 64 exceeded"))
      << req->errorMsg();
}

TEST_F(SearchEngineTest, structurallyEqualDomainsShareVariant) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "brand_s", "acme"),
               UpdateMessage::COMMIT);

  auto req = localReq(luxirNode->getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(0);
  setResetDomain(top.facet("a", "brand_s"),
                 qb::match(top.mr(), "brand_s", "acme"));
  setResetDomain(top.facet("b", "brand_s"),
                 qb::match(top.mr(), "brand_s", "acme"));
  req->schema = helper.collection().getSchema();
  req->reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ProtobufSearchParser parser(*req);
  auto* root = parser.parse();
  ReadFrameBinding reqReads(ReadFrame::independent(&req->readScope));
  req->materialize();
  auto* parsed = dynamic_cast<TopDocsReq*>(root->subOps.at("q"));
  ASSERT_NE(nullptr, parsed);
  EXPECT_EQ(2u, parsed->domainVariants.variantCount());
  EXPECT_EQ(parsed->domainVariants.variantForChild("a"),
            parsed->domainVariants.variantForChild("b"));
  ASSERT_EQ(1u, parsed->domainVariants.sourceCount());
  EXPECT_FALSE(parsed->domainVariants.sourceWeight(0)->needsScores());
  EXPECT_FALSE(parsed->domainVariants.sourceWeight(0)->allowsPruning());
}

TEST_F(SearchEngineTest, uncacheableSiblingDomainsKeepTheirMinScores) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
    flatdoc("id", "1", "tag_s", "x", "brand_s", "low", "rank_i", 1),
    flatdoc("id", "2", "tag_s", "x", "brand_s", "high", "rank_i", 3),
    flatdoc("id", "3", "tag_s", "b", "brand_s", "other", "rank_i", 4),
  }, UpdateMessage::COMMIT).success);

  for (bool reset : {false, true}) {
    SCOPED_TRACE(reset);
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection("main").topDocs("q").allQuery().limit(0);
    auto addChild = [&](std::string_view name, float minScore) {
      auto& child = top.facet(name, "brand_s").limit(-1);
      auto query = qb::rescore(top.mr(), qb::match(top.mr(), "tag_s", "x"), "rank_i");
      std::get<api::RescoreQuery>(query.kind).min_score = minScore;
      if (reset) setResetDomain(child, query);
      else appendDomainFilter(child, query);
    };
    addChild("low", 0.5f);
    addChild("high", 2.0f);
    req->execute();

    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ((std::map<std::string, int64_t>{{"high", 1}, {"low", 1}}),
              resultFacetMap(*req, "q", "low"));
    EXPECT_EQ((std::map<std::string, int64_t>{{"high", 1}}),
              resultFacetMap(*req, "q", "high"));
  }
}

TEST_F(SearchEngineTest, topDocsFilters) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "foo_w", "hello", "cat_s", "a", "size_s", "big"),
    flatdoc("id", "2", "foo_w", "hello", "cat_s", "a", "size_s", "small"),
    flatdoc("id", "3", "foo_w", "hello", "cat_s", "b", "size_s", "big"),
    flatdoc("id", "4", "foo_w", "other", "cat_s", "a", "size_s", "big"),
  }, UpdateMessage::COMMIT);

  {  // single filter narrows the query domain
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs("q").matchQuery("foo_w", "hello").countLimit().fields({"id"})
        .matchFilter("cat_s", "a");
    req->execute();
    ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    auto& docs = std::get<api::DocList>(req->responses[0]->proto.ops.at("q")->kind);
    EXPECT_EQ(2, docs.found);
  }
  {  // two filters intersect
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs("q").matchQuery("foo_w", "hello").countLimit().fields({"id"})
        .matchFilter("cat_s", "a").matchFilter("size_s", "big");
    req->execute();
    ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    auto& docs = std::get<api::DocList>(req->responses[0]->proto.ops.at("q")->kind);
    EXPECT_EQ(1, docs.found);
  }
  {  // a nested facet counts over the filtered domain
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& td = req->topDocs("q");
    td.matchQuery("foo_w", "hello").countLimit().fields({"id"})
        .matchFilter("size_s", "big");
    td.facet("cats", "cat_s").limit(-1);
    req->execute();
    ASSERT_FALSE(hasError(req->responses[0]->proto)) << req->toString();
    auto& docs = std::get<api::DocList>(req->responses[0]->proto.ops.at("q")->kind);
    EXPECT_EQ(2, docs.found);
    auto& facet = std::get<api::FacetResult>(docs.ops.at("cats")->kind);
    ASSERT_EQ(2u, facet.counts.size());
    EXPECT_EQ(1, facet.counts[0]);  // one "hello"+"big" doc in each of a and b
    EXPECT_EQ(1, facet.counts[1]);
  }
}

TEST_F(SearchEngineTest, topDocsFilterFoldMatchesExplicitBoolean) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "d1", "body_w", "apple apple", "keep_s", "yes"),
    flatdoc("id", "d2", "body_w", "apple", "keep_s", "yes"),
    flatdoc("id", "d3", "body_w", "apple apple apple", "keep_s", "no"),
    flatdoc("id", "d4", "body_w", "banana", "keep_s", "yes"),
  }, UpdateMessage::COMMIT);

  auto folded = localReq(luxirNode->getSearchEngine());
  folded->collection("main");
  folded->topDocs("q").matchQuery("body_w", "apple").withStats().fields({"id"})
      .limit(-1).matchFilter("keep_s", "yes");
  folded->execute();
  ASSERT_OK(folded);

  auto explicitFilter = localReq(luxirNode->getSearchEngine());
  explicitFilter->collection("main");
  auto& cur = explicitFilter->topDocs("q").withStats().fields({"id"}).limit(-1);
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{qb::match(cur.mr(), "body_w", "apple")},
      /*optional=*/{}, /*prohibited=*/{},
      /*filter=*/{qb::match(cur.mr(), "keep_s", "yes")});
  explicitFilter->execute();
  ASSERT_OK(explicitFilter);

  EXPECT_EQ(resultIds(*folded, "q"), resultIds(*explicitFilter, "q"));
  expectSameScoreMap(resultScoreMap(*folded, "q"),
                     resultScoreMap(*explicitFilter, "q"));
}

TEST_F(SearchEngineTest, topDocsFilterFoldMatchesPassivePath) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "d1", "body_w", "apple apple apple", "keep_s", "yes", "group_s", "x"),
    flatdoc("id", "d2", "body_w", "apple apple", "keep_s", "no", "group_s", "x"),
    flatdoc("id", "d3", "body_w", "apple", "keep_s", "yes", "group_s", "y"),
    flatdoc("id", "d4", "body_w", "apple banana", "keep_s", "yes", "group_s", "y"),
    flatdoc("id", "d5", "body_w", "banana", "keep_s", "yes", "group_s", "x"),
  }, UpdateMessage::COMMIT);

  struct Result {
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    std::map<std::string, int64_t> facets;
    int64_t count = 0;
  };

  auto run = [&](bool passive) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    req->topDocs("ranked").matchQuery("body_w", "apple").withStats().fields({"id"})
        .limit(2).matchFilter("keep_s", "yes");
    auto& count = req->topDocs("count").matchQuery("body_w", "apple")
        .countLimit().limit(0).matchFilter("keep_s", "yes");
    count.facet("groups", "group_s").limit(-1);
    {
      TopDocsFilterFoldGuard guard(passive);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Result{
      resultIds(*req, "ranked"),
      resultScoreMap(*req, "ranked"),
      resultFacetMap(*req, "count", "groups"),
      req->getMatchCount("count")
    };
  };

  auto folded = run(false);
  auto passive = run(true);
  ASSERT_EQ(2u, folded.ids.size());
  EXPECT_EQ(3, folded.count);
  EXPECT_EQ((std::map<std::string, int64_t>{{"x", 1}, {"y", 2}}), folded.facets);
  EXPECT_EQ(folded.ids, passive.ids);
  EXPECT_EQ(folded.count, passive.count);
  EXPECT_EQ(folded.facets, passive.facets);
  expectSameScoreMap(folded.scores, passive.scores);
}

TEST_F(SearchEngineTest, filteredCountBulkIntersectionSingleSegment) {
  expectFilteredCountEquivalence(luxirNode->getSearchEngine(), false);
}

TEST_F(SearchEngineTest, filteredCountBulkIntersectionMultiSegment) {
  expectFilteredCountEquivalence(luxirNode->getSearchEngine(), true);
}

TEST_F(SearchEngineTest,
       uncachedFilteredCountSelectsAndSamplesEitherPostingsLead) {
  constexpr std::string_view collection =
      "uncached_filtered_count_candidate";
  constexpr int32_t nDocs = 3 * DocsEnumMeta::L1_DOCS + 123;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});

  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  int32_t selectedCount = 0;
  int32_t overlapCount = 0;
  for (int32_t doc = 0; doc < nDocs; doc++) {
    bool selected = (doc % 8) == 0;
    bool overlap = (doc % 256) == 0;
    bool independentTail = (doc % 8) != 0 && (doc % 6) == 0;
    selectedCount += (int32_t) selected;
    overlapCount += (int32_t) overlap;

    std::string body = "dense_a dense_b";
    if (independentTail || overlap) body += " filter_tail";
    if (selected) body += " required_lead";

    std::string filter;
    if (selected) filter += "selected ";
    if (independentTail || overlap) filter += "required_tail";
    docs.push_back(flatdoc(
        "id", "candidate_" + std::to_string(doc),
        "body_w", body, "filter_w", filter));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_GT(selectedCount,
            BooleanQuery::ConjunctionBulkScorer::
                kFilteredConjunctionBatchSize);

  struct ExactRun {
    int64_t count = 0;
    int64_t engagements = 0;
    int64_t batches = 0;
    int64_t candidateWindows = 0;
    int64_t denseWindows = 0;
    int64_t tfreqBlocksDecoded = 0;
  };
  auto runExact = [&](bool disabled) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().limit(0);
    cur.rawQuery() = qb::boolean(
        cur.mr(),
        {qb::match(cur.mr(), "body_w", "required_lead"),
         qb::match(cur.mr(), "body_w", "dense_a")});
    cur.matchFilter("filter_w", "required_tail");
    ExactTermCountGuard routeGuard(disabled);
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return ExactRun{
      req->getMatchCount("q"),
      SkipStats::exactTermCountEngagements,
      SkipStats::exactTermCountBatches,
      SkipStats::filteredConjBatchCountWindows,
      SkipStats::conjDenseCountWindows,
      SkipStats::tfreqBlocksDecoded,
    };
  };

  ExactRun exact = runExact(false);
  ExactRun exactDisabled = runExact(true);
  EXPECT_EQ(overlapCount, exact.count);
  EXPECT_EQ(exactDisabled.count, exact.count);
  EXPECT_GT(exact.engagements, 0);
  EXPECT_GT(exact.batches, 1);
  EXPECT_EQ(0, exact.candidateWindows);
  EXPECT_EQ(0, exact.denseWindows);
  EXPECT_EQ(0, exact.tfreqBlocksDecoded);
  EXPECT_EQ(0, exactDisabled.engagements);

  struct Run {
    int64_t count = 0;
    int64_t candidateWindows = 0;
    int64_t candidateAdmits = 0;
    int64_t denseLatchBacks = 0;
    int64_t denseWindows = 0;
    int64_t tfreqBlocksDecoded = 0;
  };
  auto run = [&](std::string_view first, std::string_view second,
                 std::string_view filter, bool disabled = false) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().limit(0);
    cur.rawQuery() = qb::boolean(
        cur.mr(),
        {qb::match(cur.mr(), "body_w", first),
         qb::match(cur.mr(), "body_w", second)});
    cur.matchFilter("filter_w", filter);
    IntegratedFilteredCountGuard routeGuard(disabled);
    ExactTermCountGuard exactGuard(true);
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::filteredConjBatchCountWindows,
      SkipStats::filteredCountCandidateAdmits,
      SkipStats::filteredCountCandidateDenseLatchBacks,
      SkipStats::conjDenseCountWindows,
      SkipStats::tfreqBlocksDecoded,
    };
  };

  // The filter is cheapest in the first shape; the required term is cheapest
  // in the second. Both feeds exceed one batch and retain only the 1/32
  // overlap after the first tail probe.
  Run filterLead = run("filter_tail", "dense_a", "selected");
  Run requiredLead = run("required_lead", "dense_a", "required_tail");
  int64_t expectedCandidateWindows = 1
      + (selectedCount
         - BooleanQuery::ConjunctionBulkScorer::kCandidateCountSampleSize
         + BooleanQuery::ConjunctionBulkScorer::kFilteredConjunctionBatchSize
         - 1)
          / BooleanQuery::ConjunctionBulkScorer::
              kFilteredConjunctionBatchSize;
  for (const Run* result : {&filterLead, &requiredLead}) {
    EXPECT_EQ(overlapCount, result->count);
    EXPECT_EQ(expectedCandidateWindows, result->candidateWindows);
    EXPECT_GT(result->candidateAdmits, 0);
    EXPECT_EQ(0, result->denseLatchBacks);
    EXPECT_EQ(0, result->denseWindows);
    EXPECT_EQ(0, result->tfreqBlocksDecoded);
  }

  // A non-selective first tail rejects the candidate arm after one batch and
  // resumes the dense route without losing the remaining filter postings.
  Run latched = run("dense_a", "dense_b", "selected");
  EXPECT_EQ(selectedCount, latched.count);
  EXPECT_EQ(1, latched.candidateWindows);
  EXPECT_EQ(0, latched.candidateAdmits);
  EXPECT_GT(latched.denseLatchBacks, 0);
  EXPECT_GT(latched.denseWindows, 0);
  EXPECT_EQ(0, latched.tfreqBlocksDecoded);

  auto runSingleTerm = [&] {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().limit(0);
    cur.rawQuery() = qb::match(cur.mr(), "body_w", "dense_a");
    cur.matchFilter("filter_w", "selected");
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::filteredConjBatchCountWindows,
      SkipStats::filteredCountCandidateAdmits,
      SkipStats::filteredCountCandidateDenseLatchBacks,
      SkipStats::conjDenseCountWindows,
      SkipStats::tfreqBlocksDecoded,
    };
  };
  Run singleTerm = runSingleTerm();
  EXPECT_EQ(selectedCount, singleTerm.count);
  EXPECT_EQ(0, singleTerm.candidateWindows);
  EXPECT_EQ(0, singleTerm.candidateAdmits);
  EXPECT_EQ(0, singleTerm.denseLatchBacks);
  EXPECT_GT(singleTerm.denseWindows, 0);

  Run disabled = run("filter_tail", "dense_a", "selected", true);
  EXPECT_EQ(filterLead.count, disabled.count);
  EXPECT_EQ(0, disabled.candidateWindows);
  EXPECT_EQ(0, disabled.candidateAdmits);
  EXPECT_EQ(0, disabled.denseLatchBacks);
  EXPECT_GT(disabled.denseWindows, 0);
}

TEST_F(SearchEngineTest, cachedFilterHitKeepsDenseCountPath) {
  constexpr std::string_view collection = "cached_dense_count";
  CollectionHelper helper(collection);
  indexFilteredCountDocs(helper, false);
  auto cache = helper.getIndexWriter()->snapshots.readers.filterCache;

  auto first = runFilteredCount(
      luxirNode->getSearchEngine(), FilteredCountShape::TERM,
      "fat_term_single", FilteredCountPath::FOLDED, collection);
  auto second = runFilteredCount(
      luxirNode->getSearchEngine(), FilteredCountShape::TERM,
      "fat_term_single", FilteredCountPath::FOLDED, collection);
  auto beforeHit = cache->counters();
  auto hit = runFilteredCount(
      luxirNode->getSearchEngine(), FilteredCountShape::TERM,
      "fat_term_single", FilteredCountPath::FOLDED, collection);

  EXPECT_EQ(first.count, second.count);
  EXPECT_EQ(first.count, hit.count);
  EXPECT_GT(hit.denseWindows, 0);
  EXPECT_GT(cache->counters().hits, beforeHit.hits);
}

TEST_F(SearchEngineTest, cachedNumericFilterHitIgnoresShapeToggle) {
  constexpr std::string_view collection = "cached_numeric_dense_count";
  constexpr int32_t N = DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  SchemaBuilder schema;
  auto& range = schema.field("range_i");
  range.type = api::FieldDef::FieldClass::INT;
  range.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());
  std::vector<Doc> docs;
  docs.reserve(N);
  for (int32_t doc = 0; doc < N; doc++) {
    docs.push_back(flatdoc(
        "id", "cached_numeric_" + std::to_string(doc),
        "body_w", "alpha", "range_i", doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto cache = helper.getIndexWriter()->snapshots.readers.filterCache;

  struct Run {
    int64_t found;
    int64_t island;
    int64_t numericGeoIsland;
    int64_t denseWindows;
    int64_t numericArms;
  };
  auto run = [&](bool disableShapes) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").matchQuery("body_w", "alpha")
        .countLimit().limit(0);
    appendRawFilter(topDocs, qb::range(
        topDocs.mr(), "range_i", qb::valI64(topDocs.mr(), 0), nullptr,
        qb::valI64(topDocs.mr(), N / 2 - 1), nullptr));
    SkipStatsGuard stats;
    {
      WholeMembershipPlanGuard wholeGuard(true);
      NumericRangeShapeGuard shapeGuard(disableShapes);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::conjPlanUnknownIsland,
      SkipStats::conjPlanUnknownIslandNumericGeo,
      SkipStats::conjDenseCountWindows,
      SkipStats::numericPredicatePointsArms
          + SkipStats::numericPredicateComplementArms
          + SkipStats::numericPredicateZoneArms
          + SkipStats::numericPredicateSparseVerifyArms,
    };
  };

  Run first = run(false);
  Run second = run(false);
  auto beforeHit = cache->counters();
  Run hitWithShapesDisabled = run(true);
  EXPECT_EQ(first.found, second.found);
  EXPECT_EQ(first.found, hitWithShapesDisabled.found);
  EXPECT_EQ(N / 2, hitWithShapesDisabled.found);
  EXPECT_GT(cache->counters().hits, beforeHit.hits);
  EXPECT_EQ(0, hitWithShapesDisabled.island);
  EXPECT_EQ(0, hitWithShapesDisabled.numericGeoIsland);
  EXPECT_GT(hitWithShapesDisabled.denseWindows, 0);
  EXPECT_EQ(0, hitWithShapesDisabled.numericArms);
}

TEST_F(SearchEngineTest,
       conjunctionPlanReadyRoutesMatchBuiltClassification) {
  constexpr std::string_view collection = "conjunction_plan_ready_routes";
  constexpr int32_t nDocs = 2 * DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  for (int32_t doc = 0; doc < nDocs; doc++) {
    std::string filter;
    if ((doc % 4) == 0) filter += "exact ";
    if ((doc & 1) == 0) filter += "dense ";
    if ((doc % 2048) == 0) filter += "sparse";
    docs.push_back(flatdoc(
        "id", "plan_" + std::to_string(doc),
        "body_w", "alpha beta", "filter_w", filter));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  FilteredCountResult exact = runFilteredCount(
      luxirNode->getSearchEngine(), FilteredCountShape::INTERSECTION,
      "exact", FilteredCountPath::FOLDED, collection);
  EXPECT_EQ((nDocs + 3) / 4, exact.count);
  EXPECT_GT(exact.exactTermCountBatches, 0);

  FilteredCountResult dense;
  {
    ExactTermCountGuard exactGuard(true);
    IntegratedFilteredCountGuard sampleGuard(true);
    dense = runFilteredCount(
        luxirNode->getSearchEngine(), FilteredCountShape::INTERSECTION,
        "dense", FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ((nDocs + 1) / 2, dense.count);
  EXPECT_GT(dense.denseWindows, 0);

  runFilteredCount(
      luxirNode->getSearchEngine(), FilteredCountShape::INTERSECTION,
      "sparse", FilteredCountPath::FOLDED, collection);
  runFilteredCount(
      luxirNode->getSearchEngine(), FilteredCountShape::INTERSECTION,
      "sparse", FilteredCountPath::FOLDED, collection);
  FilteredCountResult sparse;
  {
    ExactTermCountGuard exactGuard(true);
    sparse = runFilteredCount(
        luxirNode->getSearchEngine(), FilteredCountShape::INTERSECTION,
        "sparse", FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ((nDocs + 2047) / 2048, sparse.count);
  EXPECT_EQ(0, sparse.denseWindows);
  EXPECT_GT(sparse.filteredConjBatchCountWindows, 0);
}

TEST_F(SearchEngineTest, cachedSparseFilterLeadsDenseCountWorkByCardinality) {
  constexpr std::string_view collection = "cached_sparse_count_clause";
  constexpr int32_t nDocs = 2 * DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  int32_t filterCard = 0;
  for (int32_t doc = 0; doc < nDocs; doc++) {
    bool selected = (doc % 100) == 0;
    filterCard += (int32_t) selected;
    docs.push_back(flatdoc(
        "id", "clause_" + std::to_string(doc),
        "body_w", "alpha beta",
        "filter_w", selected ? "selected" : "other"));
  }
  ASSERT_GT(filterCard, nDocs / BooleanQuery::ConjunctionBulkScorer::
      kTermTailDenseThresholdInverse);
  ASSERT_LE(filterCard, DocSetBuilder::arrayLimitFor(nDocs));
  auto indexed = helper.indexAll(docs, UpdateMessage::COMMIT);
  ASSERT_TRUE(indexed.success) << indexed.error_message;
  auto cache = helper.getIndexWriter()->snapshots.readers.filterCache;

  // Default admission is two sightings: warm through publication, then
  // measure a true hit whose DocSet is a costed conjunction clause.
  {
    FilterClauseCountGuard enabled(false);
    runFilteredCount(luxirNode->getSearchEngine(),
                     FilteredCountShape::INTERSECTION, "selected",
                     FilteredCountPath::FOLDED, collection);
    runFilteredCount(luxirNode->getSearchEngine(),
                     FilteredCountShape::INTERSECTION, "selected",
                     FilteredCountPath::FOLDED, collection);
  }
  auto beforeHit = cache->counters();
  FilteredCountResult routed;
  {
    FilterClauseCountGuard enabled(false);
    routed = runFilteredCount(luxirNode->getSearchEngine(),
                              FilteredCountShape::INTERSECTION, "selected",
                              FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ(filterCard, routed.count);
  EXPECT_GT(routed.denseWindows, 0);
  EXPECT_LE(routed.denseWindows, filterCard);
  // Every ratcheted window contains a lead-filter doc. The DocSet fill itself
  // does no postings fill, and the first term fill drops below the crossover,
  // so full clause fills are bounded by those nonempty filter windows.
  EXPECT_LE(routed.bulkFillCalls, routed.denseWindows);
  EXPECT_GT(cache->counters().hits, beforeHit.hits);

  FilteredCountResult legacy;
  {
    FilterClauseCountGuard disabled(true);
    legacy = runFilteredCount(luxirNode->getSearchEngine(),
                              FilteredCountShape::INTERSECTION, "selected",
                              FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ(routed.count, legacy.count);
  EXPECT_LE(routed.denseWindows, legacy.denseWindows);
  // Negative control: the disabled route leaves the cached DocSet as a
  // call-time domain, so the query clauses perform extra full window fills
  // before the filter can reject anything.
  EXPECT_GT(legacy.bulkFillCalls, legacy.denseWindows);
}

TEST_F(SearchEngineTest, cachedDocSetSparseLeadKeepsTermWordProbes) {
  constexpr std::string_view collection = "cached_docset_sparse_lead";
  constexpr int32_t nDocs = 2 * DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  int32_t filterCard = 0;
  for (int32_t doc = 0; doc < nDocs; doc++) {
    bool selected = (doc % 2048) == 0;
    filterCard += (int32_t) selected;
    docs.push_back(flatdoc(
        "id", "sparse_lead_" + std::to_string(doc),
        "body_w", "alpha beta",
        "filter_w", selected ? "selected" : "other"));
  }
  ASSERT_LT(filterCard, nDocs / BooleanQuery::ConjunctionBulkScorer::
      kTermTailDenseThresholdInverse);
  auto indexed = helper.indexAll(docs, UpdateMessage::COMMIT);
  ASSERT_TRUE(indexed.success) << indexed.error_message;

  {
    FilterClauseCountGuard enabled(false);
    runFilteredCount(luxirNode->getSearchEngine(),
                     FilteredCountShape::INTERSECTION, "selected",
                     FilteredCountPath::FOLDED, collection);
    runFilteredCount(luxirNode->getSearchEngine(),
                     FilteredCountShape::INTERSECTION, "selected",
                     FilteredCountPath::FOLDED, collection);
  }
  FilteredCountResult routed;
  {
    FilterClauseCountGuard enabled(false);
    routed = runFilteredCount(luxirNode->getSearchEngine(),
                              FilteredCountShape::INTERSECTION, "selected",
                              FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ(filterCard, routed.count);
  EXPECT_EQ(0, routed.denseWindows);
  EXPECT_EQ(0, routed.sparseFallbacks);
  EXPECT_GT(routed.filteredConjBatchCountWindows, 0);
  EXPECT_GT(routed.docsOnlyWordProbeAdvances, 0);
  EXPECT_EQ(0, routed.tfreqBlocksDecoded);

  FilteredCountResult legacy;
  {
    FilterClauseCountGuard disabled(true);
    legacy = runFilteredCount(luxirNode->getSearchEngine(),
                              FilteredCountShape::INTERSECTION, "selected",
                              FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ(routed.count, legacy.count);
  EXPECT_EQ(0, legacy.sparseFallbacks);
  EXPECT_EQ(0, legacy.filteredConjBatchCountWindows);

  FilteredCountResult unbatched;
  {
    FilterClauseCountGuard enabled(false);
    FilteredConjunctionBatchGuard disabled(true);
    unbatched = runFilteredCount(luxirNode->getSearchEngine(),
                                 FilteredCountShape::INTERSECTION, "selected",
                                 FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ(routed.count, unbatched.count);
  EXPECT_GT(unbatched.sparseFallbacks, 0);
  EXPECT_EQ(0, unbatched.filteredConjBatchCountWindows);
}

TEST_F(SearchEngineTest, cachedDocSetBatchesExactScoredTerm) {
  constexpr std::string_view collection = "cached_docset_scored_term";
  constexpr int32_t nDocs = 2 * DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  int32_t filterCard = 0;
  for (int32_t doc = 0; doc < nDocs; doc++) {
    bool selected = (doc % 100) == 0;
    filterCard += (int32_t) selected;
    docs.push_back(flatdoc(
        "id", "scored_term_" + std::to_string(doc),
        "body_w", "alpha beta",
        "filter_w", selected ? "selected" : "other"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Result {
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    int64_t count;
    int64_t engagements;
  };
  auto run = [&](bool disabled) {
    FilteredConjunctionBatchGuard guard(disabled);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().withStats()
        .fields({"id"}).limit(100);
    cur.rawQuery() = filteredCountBody(cur.mr(), FilteredCountShape::TERM);
    cur.matchFilter("filter_w", "selected");
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Result{
      resultIds(*req, "q"),
      resultScoreMap(*req, "q"),
      req->getMatchCount("q"),
      SkipStats::filteredConjBatchEngagements,
    };
  };

  run(false);
  run(false);
  Result batch = run(false);
  Result legacy = run(true);
  EXPECT_EQ(filterCard, batch.count);
  EXPECT_EQ(legacy.count, batch.count);
  EXPECT_EQ(legacy.ids, batch.ids);
  expectSameScoreMap(legacy.scores, batch.scores);
  EXPECT_GT(batch.engagements, 0);
  EXPECT_EQ(0, legacy.engagements);
}

TEST_F(SearchEngineTest, sparseFilteredTopKRerouteAdmitsConjunctionShapes) {
  constexpr std::string_view collection = "sparse_filtered_topk_reroute";
  CollectionHelper helper(collection);
  indexSparseFilteredTopKDocs(helper);
  auto& engine = luxirNode->getSearchEngine();

  for (FilteredCountShape shape :
       {FilteredCountShape::TERM, FilteredCountShape::INTERSECTION,
        FilteredCountShape::PHRASE}) {
    SparseFilteredTopKResult pruned;
    {
      SparseFilteredTopKRerouteGuard guard(true);
      pruned = runSparseFilteredTopK(
          engine, collection, shape, "sparse", 10);
    }
    SparseFilteredTopKResult routed;
    {
      SparseFilteredTopKRerouteGuard guard(false);
      routed = runSparseFilteredTopK(
          engine, collection, shape, "sparse", 10);
    }
    EXPECT_EQ(pruned.ids, routed.ids);
    expectSameScoreMap(pruned.scores, routed.scores);
    EXPECT_EQ(0, pruned.reroutes);
    EXPECT_EQ(1, routed.reroutes);
  }

  SparseFilteredTopKRerouteGuard guard(false);
  auto dense = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::TERM, "dense", 10);
  EXPECT_EQ(0, dense.reroutes);
  EXPECT_EQ(1, dense.densityRejects);

  auto exact = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::TERM, "sparse", 10, true);
  EXPECT_EQ(1, exact.reroutes);

  auto unfiltered = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::TERM, "", 10);
  EXPECT_EQ(0, unfiltered.reroutes);
}

TEST_F(SearchEngineTest,
       wholeTopKCountFactPreservesFoldedSparseRankingDisposition) {
  constexpr std::string_view collection =
      "whole_topk_count_sparse_reroute";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  indexSparseFilteredTopKDocs(helper);
  auto& engine = helper.getSearchEngine();

  SparseFilteredTopKResult countFree = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::INTERSECTION,
      "between", 100);
  SparseFilteredTopKResult bypass = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::INTERSECTION,
      "between", 100, true);
  auto wire = localReq(engine);
  auto body = filteredCountBody(wire->mr, FilteredCountShape::INTERSECTION);
  auto query = qb::boolean(wire->mr, {body}, {}, {},
      {qb::match(wire->mr, "filter_w", "between")});
  seedWholeMembership(helper, query);
  SparseFilteredTopKResult hit = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::INTERSECTION,
      "between", 100, true);

  EXPECT_EQ(countFree.ids, bypass.ids);
  EXPECT_EQ(countFree.ids, hit.ids);
  expectSameScoreMap(countFree.scores, bypass.scores);
  expectSameScoreMap(countFree.scores, hit.scores);
  EXPECT_EQ(1, countFree.reroutes);
  EXPECT_EQ(1, bypass.reroutes);
  EXPECT_EQ(1, hit.reroutes);
  EXPECT_EQ(0, countFree.wholeHits + countFree.wholeBuilds
                   + countFree.wholeBypasses);
  EXPECT_EQ(1, bypass.wholeBypasses);
  EXPECT_EQ(1, bypass.wholeFallbackSuppliers);
  EXPECT_EQ(0, hit.wholeHits);
  EXPECT_EQ(0, hit.wholeFallbackSuppliers);
}

TEST_F(SearchEngineTest,
       wholeTopKCountFactUsesCountFreeMaxScoreRankingAccounting) {
  constexpr std::string_view collection = "whole_topk_count_max_score";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  std::vector<Doc> docs;
  docs.reserve(2048);
  for (int32_t doc = 0; doc < 2048; doc++) {
    std::string body = "filler";
    if ((doc & 1) == 0) body += " s3maxa";
    if ((doc % 7) == 0) {
      body += " s3maxb s3maxb s3maxb s3maxb";
    }
    docs.push_back(flatdoc(
        "id", "max_" + std::to_string(doc), "body_w", body));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  WholeTopKRun bypass = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::UNION,
      "s3max", 10);
  auto wire = localReq(helper.getSearchEngine());
  seedWholeMembership(helper, wholeTopKQuery(wire->mr, WholeTopKFamily::UNION, "s3max", false));
  WholeTopKRun hit = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::UNION,
      "s3max", 10);
  WholeTopKRun countFree = runWholeTopK(
      helper.getSearchEngine(), collection, WholeTopKFamily::UNION,
      "s3max", 10, false, false);

  expectSameWholeTopK(bypass, hit);
  EXPECT_EQ(countFree.ids, hit.ids);
  expectSameScoreMap(countFree.scores, hit.scores);
  EXPECT_EQ(0, hit.hits);
  EXPECT_EQ(1, hit.cardinalityCounts);
  EXPECT_EQ(0, countFree.hits + countFree.builds
                   + countFree.bypasses + countFree.constants);
  EXPECT_GT(countFree.maxScoreOuterWindows, 0);
  EXPECT_EQ(countFree.maxScoreOuterWindows, hit.maxScoreOuterWindows);
  EXPECT_EQ(countFree.maxScoreBufferCompactions,
            hit.maxScoreBufferCompactions);
  EXPECT_EQ(countFree.maxScoreDeadOuterJumps,
            hit.maxScoreDeadOuterJumps);
}

TEST_F(SearchEngineTest,
       sparseFilteredTermUnionTopKReroutePreservesResults) {
  constexpr std::string_view collection = "sparse_filtered_union_topk";
  CollectionHelper helper(collection);
  indexSparseFilteredTopKDocs(helper);
  auto& engine = luxirNode->getSearchEngine();

  SparseFilteredTopKResult routed;
  {
    SparseFilteredTopKRerouteGuard guard(false);
    routed = runSparseFilteredTopK(
        engine, collection, FilteredCountShape::UNION, "sparse", 5);
  }
  SparseFilteredTopKResult pruned;
  {
    SparseFilteredTopKRerouteGuard guard(true);
    pruned = runSparseFilteredTopK(
        engine, collection, FilteredCountShape::UNION, "sparse", 5);
  }

  EXPECT_EQ(pruned.ids, routed.ids);
  expectSameScoreMap(pruned.scores, routed.scores);
  EXPECT_EQ(1, routed.reroutes);
  EXPECT_EQ(1, routed.unionReroutes);
  EXPECT_GT(routed.disjunctionBatchScoreWindows, 0);
  EXPECT_EQ(0, pruned.reroutes);
}

// The reroute's filter cost counts only the segments the query can match:
// a segment where the term is outside the dictionary bounds adds nothing,
// however dense the filter is there. A query no segment can match is not
// rerouted.
TEST_F(SearchEngineTest, sparseFilteredTopKCostSkipsPrunedSegments) {
  constexpr std::string_view collection = "sparse_filtered_topk_pruned";
  CollectionHelper helper(collection);
  indexSparseFilteredTopKDocs(helper);  // half "dense", no "zulu"
  std::vector<Doc> docs;
  for (int doc = 0; doc < 16; doc++) {
    docs.push_back(flatdoc("id", "zulu_" + std::to_string(doc), "body_w", "zulu",
                           "filter_w", doc % 8 == 0 ? "dense" : "other"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto run = [&](std::string_view term) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    req->topDocs("q").getScores().fields({"id"}).limit(10).matchQuery("body_w", term).matchFilter("filter_w", "dense");
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return std::tuple(resultIds(*req, "q"), SkipStats::sparseFilteredTopKReroutes,
                      SkipStats::sparseFilteredTopKShapeRejects);
  };
  std::vector<std::string> expected;
  {
    SparseFilteredTopKRerouteGuard guard(true);
    expected = std::get<0>(run("zulu"));
  }
  SparseFilteredTopKRerouteGuard guard(false);
  auto [ids, reroutes, shapeRejects] = run("zulu");
  EXPECT_EQ(2u, ids.size());
  EXPECT_EQ(expected, ids);
  EXPECT_EQ(1, reroutes);
  auto [none, noneReroutes, noneRejects] = run("zzzz");
  EXPECT_TRUE(none.empty());
  EXPECT_EQ(0, noneReroutes);
  EXPECT_EQ(1, noneRejects);
}

TEST_F(SearchEngineTest, sparseFilteredTopKRerouteUsesFamilyDensityKnees) {
  constexpr std::string_view collection = "sparse_filtered_topk_knees";
  CollectionHelper helper(collection);
  indexSparseFilteredTopKDocs(helper);
  SparseFilteredTopKRerouteGuard guard(
      false, false, {32, 32, 32}, {64, 64, 64});
  auto& engine = luxirNode->getSearchEngine();

  auto conjunction = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::INTERSECTION, "between", 100);
  auto termUnion = runSparseFilteredTopK(
      engine, collection, FilteredCountShape::UNION, "between", 100);

  EXPECT_EQ(1, conjunction.reroutes);
  EXPECT_EQ(0, conjunction.unionReroutes);
  EXPECT_EQ(0, termUnion.reroutes);
  EXPECT_EQ(1, termUnion.densityRejects);
}

TEST_F(SearchEngineTest, sparseFilteredTermUnionDisableRestoresPrunedPath) {
  constexpr std::string_view collection =
      "sparse_filtered_union_topk_disable";
  CollectionHelper helper(collection);
  indexSparseFilteredTopKDocs(helper);
  auto& engine = luxirNode->getSearchEngine();

  SparseFilteredTopKResult routed;
  {
    SparseFilteredTopKRerouteGuard guard(false);
    routed = runSparseFilteredTopK(
        engine, collection, FilteredCountShape::UNION, "sparse", 5);
  }
  SparseFilteredTopKResult pruned;
  {
    SparseFilteredTopKRerouteGuard guard(false, true);
    pruned = runSparseFilteredTopK(
        engine, collection, FilteredCountShape::UNION, "sparse", 5);
  }

  EXPECT_EQ(routed.ids, pruned.ids);
  expectSameScoreMap(routed.scores, pruned.scores);
  EXPECT_EQ(1, routed.unionReroutes);
  EXPECT_GT(routed.disjunctionBatchScoreWindows, 0);
  EXPECT_EQ(0, pruned.reroutes);
  EXPECT_EQ(0, pruned.disjunctionBatchScoreWindows);
}

TEST_F(SearchEngineTest, cachedSparseFilterDrivesDisjunctionBatch) {
  constexpr std::string_view collection = "cached_sparse_disjunction_batch";
  constexpr int32_t nDocs = 2 * DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  int32_t filterCard = 0;
  for (int32_t doc = 0; doc < nDocs; doc++) {
    bool selected = (doc % 1000) == 0;
    filterCard += (int32_t) selected;
    std::string body = (doc & 1) == 0 ? "beta" : "gamma";
    if ((doc % 7) == 0) {
      body += " beta gamma";
    }
    docs.push_back(flatdoc(
      "id", "disj_batch_" + std::to_string(doc),
        "body_w", body,
        "filter_w", selected ? "selected" : "other",
        "group_s", (doc & 1) == 0 ? "even" : "odd"));
  }
  ASSERT_LE(filterCard, nDocs
      / BooleanQuery::kFilteredDisjunctionBatchDensityInverse);
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  {
    FilteredDisjunctionBatchGuard enabled(false);
    auto cold = runFilteredCount(
        luxirNode->getSearchEngine(), FilteredCountShape::UNION, "selected",
        FilteredCountPath::FOLDED, collection);
    EXPECT_EQ(0, cold.ownedFilterMaterializations);
    EXPECT_EQ(0, cold.ownedFilterServes);
    EXPECT_GT(cold.filteredDisjBatchEngagements, 0);
    EXPECT_GT(
        cold.filteredDisjBatchPostingsFeedEngagements, 0);
    runFilteredCount(luxirNode->getSearchEngine(),
                     FilteredCountShape::UNION, "selected",
                     FilteredCountPath::FOLDED, collection);
  }
  FilteredCountResult batchCount;
  {
    FilteredDisjunctionBatchGuard enabled(false);
    batchCount = runFilteredCount(
        luxirNode->getSearchEngine(), FilteredCountShape::UNION,
        "selected", FilteredCountPath::FOLDED, collection);
  }
  FilteredCountResult pullCount;
  {
    FilteredDisjunctionBatchGuard disabled(true);
    pullCount = runFilteredCount(
        luxirNode->getSearchEngine(), FilteredCountShape::UNION,
        "selected", FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ(filterCard, batchCount.count);
  EXPECT_EQ(batchCount.count, pullCount.count);
  EXPECT_GT(batchCount.filteredDisjBatchEngagements, 0);
  EXPECT_GT(batchCount.filteredDisjBatchCountWindows, 0);
  EXPECT_LE(batchCount.filteredDisjBatchCountWindows, filterCard);
  EXPECT_EQ(0, pullCount.filteredDisjBatchEngagements);

  FilteredCountResult uncompactedCount;
  {
    FilteredDisjunctionCountCompactionGuard disabled(true);
    uncompactedCount = runFilteredCount(
        luxirNode->getSearchEngine(), FilteredCountShape::UNION,
        "selected", FilteredCountPath::FOLDED, collection);
  }
  EXPECT_EQ(batchCount.count, uncompactedCount.count);
  EXPECT_GT(uncompactedCount.filteredDisjBatchCountWindows, 0);

  {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().limit(0);
    cur.rawQuery() = filteredCountBody(cur.mr(), FilteredCountShape::UNION);
    cur.matchFilter("filter_w", "selected");
    cur.facet("groups", "group_s").limit(-1);
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(filterCard, req->getMatchCount("q"));
    EXPECT_EQ((std::map<std::string, int64_t>{{"even", filterCard}}),
              resultFacetMap(*req, "q", "groups"));
    EXPECT_EQ(0, SkipStats::exactDomainDocSetCollections);
    EXPECT_GT(SkipStats::exactDomainStreamFallbacks, 0);
    EXPECT_GT(SkipStats::filteredDisjBatchCountWindows, 0);
  }

  struct TopResult {
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    int64_t count;
    int64_t scoreWindows;
  };
  auto runTopCount = [&](bool disabled) {
    FilteredDisjunctionBatchGuard guard(disabled);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().withStats()
        .fields({"id"}).limit(100);
    cur.rawQuery() = filteredCountBody(cur.mr(), FilteredCountShape::UNION);
    cur.matchFilter("filter_w", "selected");
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return TopResult{
      resultIds(*req, "q"),
      resultScoreMap(*req, "q"),
      req->getMatchCount("q"),
      SkipStats::filteredDisjBatchScoreWindows,
    };
  };
  TopResult batchTop = runTopCount(false);
  TopResult pullTop = runTopCount(true);
  EXPECT_EQ(filterCard, batchTop.count);
  EXPECT_EQ(batchTop.count, pullTop.count);
  EXPECT_EQ(batchTop.ids, pullTop.ids);
  expectSameScoreMap(pullTop.scores, batchTop.scores);
  EXPECT_GT(batchTop.scoreWindows, 0);
  EXPECT_EQ(0, pullTop.scoreWindows);
}

TEST_F(SearchEngineTest, cachedSparseFilterLeadsPhraseDisjunctionPull) {
  constexpr std::string_view collection = "cached_phrase_disjunction_pull";
  constexpr int32_t nDocs = 2 * DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  for (int32_t doc = 0; doc < nDocs; doc++) {
    std::string body = (doc % 3) == 0
        ? "to be or not to be" : "to not be or to be";
    if ((doc % 11) == 0) body += " hamlet";
    docs.push_back(flatdoc(
        "id", "phrase_pull_" + std::to_string(doc),
        "body_w", body,
        "filter_w", (doc % 100) == 0 ? "selected" : "other"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Result {
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    int64_t count;
    int64_t engagements;
    int64_t phraseVerifies;
    int64_t ownedMaterializations;
    int64_t directApproxEngagements;
  };
  auto run = [&](bool disabled) {
    FilteredDisjunctionBatchGuard guard(disabled);
    WholeMembershipPlanGuard wholeGuard(true);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().withStats()
        .fields({"id"}).limit(100);
    cur.rawQuery() = qb::boolean(cur.mr(), {},
        {qb::phraseWords(
             cur.mr(), "body_w", {"to", "be", "or", "not", "to", "be"}),
         qb::match(cur.mr(), "body_w", "hamlet")});
    cur.matchFilter("filter_w", "selected");
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Result{
      resultIds(*req, "q"),
      resultScoreMap(*req, "q"),
      req->getMatchCount("q"),
      SkipStats::filteredDisjBatchEngagements,
      SkipStats::phraseVerifies,
      SkipStats::ownedFilterMaterializations,
      SkipStats::conjExactDirectApproxEngagements,
    };
  };

  Result cold = run(false);
  EXPECT_EQ(0, cold.ownedMaterializations);
  EXPECT_GT(cold.directApproxEngagements, 0);
  run(false);
  Result routed = run(false);
  Result bodyBulk = run(true);
  EXPECT_EQ(bodyBulk.count, routed.count);
  EXPECT_EQ(bodyBulk.ids, routed.ids);
  expectSameScoreMap(bodyBulk.scores, routed.scores);
  EXPECT_EQ(0, routed.engagements);
  EXPECT_EQ(0, bodyBulk.engagements);
  EXPECT_GT(routed.directApproxEngagements, 0);
  EXPECT_EQ(0, bodyBulk.directApproxEngagements);
  EXPECT_LT(routed.phraseVerifies, bodyBulk.phraseVerifies);
}

TEST_F(SearchEngineTest, exactCountTopKRoutesAtFilterUnionCostBoundary) {
  constexpr std::string_view collection = "exact_count_topk_composition";
  constexpr int32_t nDocs = DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{
        .minSegmentDocs = 0,
        .admissionThreshold = 100,
      });
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  for (int32_t doc = 0; doc < nDocs; doc++) {
    std::string body = "filler";
    if (doc < 30) body += " alpha";
    if (doc >= 30 && doc < 60) body += " beta";
    std::string filter;
    if (doc < 40) filter += "sparse ";
    if (doc < 60) filter += "equal";
    docs.push_back(flatdoc(
        "id", "compose_" + std::to_string(doc),
        "body_w", body,
        "filter_w", filter.empty() ? "other" : filter));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_GE(40, nDocs
      / TopDocsReq::kExactCountTopKMinCandidateDensityInverse);
  ASSERT_LE(40, nDocs
      / TopDocsReq::
          kExactCountTopKSparseFilterSinglePassDensityInverse);

  struct Result {
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    int64_t count;
    int64_t compositions;
    int64_t sparseSinglePassRejects;
    int64_t wholeBypasses;
  };
  auto run = [&](std::string_view filter, bool disableSparseDecision) {
    TopKCountCompositionGuard compositionGuard(
        false, TopDocsReq::kExactCountTopKMinCandidateDensityInverse);
    SparseExactCountSinglePassGuard sparseGuard(
        disableSparseDecision);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().withStats()
        .fields({"id"}).limit(100);
    cur.rawQuery() = qb::boolean(cur.mr(), {},
        {qb::match(cur.mr(), "body_w", "alpha"),
         qb::match(cur.mr(), "body_w", "beta")});
    cur.matchFilter("filter_w", filter);
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Result{
      resultIds(*req, "q"),
      resultScoreMap(*req, "q"),
      req->getMatchCount("q"),
      SkipStats::exactCountTopKCompositions,
      SkipStats::exactCountTopKSparseFilterSinglePassRejects,
      SkipStats::wholeTopKCountBypasses,
    };
  };

  Result singlePass = run("sparse", false);
  Result forcedComposition = run("sparse", true);
  EXPECT_EQ(forcedComposition.count, singlePass.count);
  EXPECT_EQ(forcedComposition.ids, singlePass.ids);
  EXPECT_EQ(forcedComposition.scores, singlePass.scores);
  EXPECT_EQ(0, singlePass.compositions);
  EXPECT_GT(singlePass.sparseSinglePassRejects, 0);
  EXPECT_EQ(1, singlePass.wholeBypasses);
  EXPECT_GT(forcedComposition.compositions, 0);
  EXPECT_EQ(0, forcedComposition.sparseSinglePassRejects);
  EXPECT_EQ(1, forcedComposition.wholeBypasses);

  Result equalCosts = run("equal", false);
  EXPECT_EQ(60, equalCosts.count);
  EXPECT_GT(equalCosts.compositions, 0);
  EXPECT_EQ(0, equalCosts.sparseSinglePassRejects);
  EXPECT_EQ(1, equalCosts.wholeBypasses);
}

// Text queries leave minShouldMatch unset; an exact count must still
// compose with a pruned ranking instead of scoring every match.
TEST_F(SearchEngineTest, exactCountComposesForUnfilteredTextQueries) {
  constexpr std::string_view collection = "exact_composition_text";
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 3000; doc++) {
    std::string body = "filler";
    if ((doc % 2) == 0) body += " alpha";
    if ((doc % 3) == 0) body += " beta";
    if ((doc % 5) == 0) body += " alpha beta";
    if ((doc % 11) == 0) body += " beta beta gamma";
    std::string title = (doc % 7) == 0 ? "alpha title" : "title";
    docs.push_back(flatdoc("id", "text_" + std::to_string(doc),
                           "body_w", body, "title_w", title));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Result {
    int64_t count;
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    int64_t compositions;
  };
  auto run = [&](auto makeQuery, bool disableComposition) {
    // A resident membership from an earlier run would answer the count.
    WholeMembershipPlanGuard wholeGuard(true);
    TopKCountCompositionGuard compositionGuard(
        disableComposition,
        TopDocsReq::kExactCountTopKMinCandidateDensityInverse);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().getScores()
        .fields({"id"}).limit(10);
    cur.rawQuery() = makeQuery(cur.mr());
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Result{req->getMatchCount("q"), resultIds(*req, "q"),
                  resultScoreMap(*req, "q"),
                  SkipStats::exactCountTopKCompositions};
  };
  auto check = [&](std::string_view name, auto makeQuery) {
    SCOPED_TRACE(name);
    Result composed = run(makeQuery, false);
    Result exhaustive = run(makeQuery, true);
    EXPECT_GT(composed.compositions, 0);
    EXPECT_EQ(0, exhaustive.compositions);
    EXPECT_EQ(exhaustive.count, composed.count);
    EXPECT_EQ(exhaustive.ids, composed.ids);
    expectBitIdenticalScoreMap(exhaustive.scores, composed.scores);
  };

  check("match", [](auto& mr) {
    return qb::match(mr, "body_w", "alpha beta gamma");
  });
  check("boolean", [](auto& mr) {
    return qb::boolean(mr, {},
        {qb::match(mr, "body_w", "alpha"), qb::match(mr, "body_w", "beta")});
  });
  check("multi_match", [](auto& mr) {
    return qb::multiMatch(mr, "alpha beta gamma alpha",
                          {{"body_w", {}}, {"title_w", 2.0f}});
  });
  check("phrase", [](auto& mr) {
    return qb::phraseText(mr, "body_w", "alpha beta");
  });
  for (std::string_view program : {"add(score,1)", "sub(100,score)", "mul(score,score)"}) {
    check(program, [program](auto& mr) {
      return qb::rescore(mr, qb::phraseWords(mr, "body_w", {"alpha", "beta"}), program);
    });
  }
}

// Here the order in which a union adds up decides between two hits. A clause
// given twice is one plain term, and a clause without matches changes nothing,
// so the ranking adds the largest first, on a repeat as well.
TEST_F(SearchEngineTest, exactCountOfUnionKeepsItsWinnerBesideSparseFilter) {
  constexpr std::string_view collection = "exact_composition_sum_order";
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  for (int doc = 0; doc < 5000; doc++) {
    auto word = [&](std::string_view w, int from, int to) { return doc >= from && doc < to ? w : "pad"; };
    docs.push_back(flatdoc("id", std::to_string(doc),
                           "body_w", std::format("{} {} {}", word("alpha", 0, 37), word("beta", 1, 38), word("gamma", 0, 37)),
                           "filter_w", doc < 2 || (doc >= 1024 && doc < 1135) ? "keep" : "other"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
  for (int times = 0; times < 2; times++) {
    auto req = localReq(luxirNode->getSearchEngine());
    auto& top = req->collection(collection).topDocs("q").withStats().fields({"id"}).limit(1);
    auto& mr = top.mr();
    auto gamma = qb::boost(mr, qb::match(mr, "body_w", "gamma"), 1 << 24);
    top.rawQuery() = qb::boolean(mr, {}, {qb::match(mr, "body_w", "alpha"), qb::match(mr, "body_w", "beta"), gamma, gamma,
                                          qb::multiMatch(mr, "absent", {{"body_w", 2.0f}})},
                                 {}, {qb::match(mr, "filter_w", "keep")}, 1);
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(2, req->getMatchCount("q"));
    EXPECT_EQ(std::vector<std::string>{"0"}, resultIds(*req, "q"));
  }
}

TEST_F(SearchEngineTest,
       exactCompositionFilteredUnionWithTiedScoresMatchesExhaustive) {
  constexpr std::string_view collection =
      "exact_composition_constant_ranking";
  constexpr int32_t nDocs = DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  std::vector<Doc> docs;
  docs.reserve((size_t) nDocs);
  for (int32_t doc = 0; doc < nDocs; doc++) {
    std::string body = "filler";
    if (doc < 30) body += " alpha";
    if (doc >= 30 && doc < 60) body += " beta";
    docs.push_back(flatdoc(
        "id", "constant_rank_" + std::to_string(doc),
        "body_w", body,
        "filter_w", doc < 60 ? "keep" : "other"));
  }
  auto indexed = helper.indexAll(docs, UpdateMessage::COMMIT);
  ASSERT_TRUE(indexed.success) << indexed.error_message;

  struct Result {
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    int64_t count;
    int64_t fallbacks;
    int64_t exactCompositionRejects;
    int64_t profitabilityRejects;
    int64_t sparseRejects;
    int64_t compositions;
  };
  auto run = [&](bool disableComposition) {
    WholeMembershipPlanGuard wholeGuard(true);
    TopKCountCompositionGuard compositionGuard(
        disableComposition,
        TopDocsReq::kExactCountTopKMinCandidateDensityInverse);
    SparseFilteredTopKRerouteGuard rerouteGuard(true);
    FilteredDisjunctionBatchGuard batchGuard(true);
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& cur = req->topDocs("q").countLimit().withStats()
        .fields({"id"}).limit(100);
    cur.rawQuery() = qb::boolean(cur.mr(), {},
        {qb::match(cur.mr(), "body_w", "alpha"),
         qb::match(cur.mr(), "body_w", "beta")});
    cur.matchFilter("filter_w", "keep");
    SkipStatsGuard statsGuard;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Result{
      resultIds(*req, "q"),
      resultScoreMap(*req, "q"),
      req->getMatchCount("q"),
      SkipStats::exactCountTopKBulkFallbacks,
      SkipStats::bulkBuiltThenRejectedExactComposition,
      SkipStats::exactCountTopKProfitabilityRejects,
      SkipStats::exactCountTopKSparseFilterSinglePassRejects,
      SkipStats::exactCountTopKCompositions,
    };
  };

  Result planned = run(false);
  Result oldShape = run(true);
  EXPECT_EQ(oldShape.count, planned.count);
  EXPECT_EQ(oldShape.ids, planned.ids);
  EXPECT_EQ(oldShape.scores, planned.scores);
  ASSERT_FALSE(planned.scores.empty());
  float score = planned.scores.begin()->second;
  for (const auto& [id, candidateScore] : planned.scores) {
    unused(id);
    EXPECT_EQ(score, candidateScore);
  }
  EXPECT_GT(planned.compositions, 0)
      << planned.fallbacks << " " << planned.profitabilityRejects
      << " " << planned.sparseRejects;
  EXPECT_EQ(0, planned.exactCompositionRejects);
}

TEST_F(SearchEngineTest, unfilteredCountDoesNotConstructFilterClause) {
  constexpr std::string_view collection = "unfiltered_count_clause_guard";
  CollectionHelper helper(collection);
  indexFilteredCountDocs(helper, false);

  FilteredCountResult enabled;
  {
    FilterClauseCountGuard guard(false);
    enabled = runUnfilteredCount(luxirNode->getSearchEngine(),
                                 FilteredCountShape::INTERSECTION, collection);
  }
  FilteredCountResult disabled;
  {
    FilterClauseCountGuard guard(true);
    disabled = runUnfilteredCount(luxirNode->getSearchEngine(),
                                  FilteredCountShape::INTERSECTION, collection);
  }
  EXPECT_EQ(enabled.count, disabled.count);
  EXPECT_EQ(enabled.denseWindows, disabled.denseWindows);
  EXPECT_EQ(enabled.disjGroupWindows, disabled.disjGroupWindows);
  EXPECT_EQ(enabled.sparseFallbacks, disabled.sparseFallbacks);
  EXPECT_EQ(enabled.bulkFillCalls, disabled.bulkFillCalls);
  EXPECT_EQ(enabled.docsOnlyWordProbeAdvances,
            disabled.docsOnlyWordProbeAdvances);
  EXPECT_EQ(enabled.tfreqBlocksDecoded, disabled.tfreqBlocksDecoded);
}

TEST_F(SearchEngineTest, sparseConstantPullDispatchUsesInclusiveArrayThreshold) {
  CollectionHelper helper;
  indexSparseConstantDispatchDocs(helper);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), 1u);
  ASSERT_EQ(reader->segments()[0].maxDoc(), 1024);
  ASSERT_EQ(DocSetBuilder::arrayLimitFor(1024), 32);

  auto atLimitBaseline = runSparseConstantDispatch(
      luxirNode->getSearchEngine(), "limit_s", true);
  auto atLimit = runSparseConstantDispatch(
      luxirNode->getSearchEngine(), "limit_s", false);
  EXPECT_EQ(atLimit.pullCollections, 1);
  EXPECT_EQ(atLimit.domainWindows, 0);
  EXPECT_EQ(atLimit.bulkFillCalls, 0);
  EXPECT_EQ(atLimit.found, 32);
  EXPECT_EQ(atLimit.ids, atLimitBaseline.ids);
  EXPECT_EQ(atLimit.found, atLimitBaseline.found);
  EXPECT_EQ(atLimit.facets, atLimitBaseline.facets);

  auto overLimitBaseline = runSparseConstantDispatch(
      luxirNode->getSearchEngine(), "over_s", true);
  auto overLimit = runSparseConstantDispatch(
      luxirNode->getSearchEngine(), "over_s", false);
  EXPECT_EQ(overLimit.pullCollections, 0);
  EXPECT_GT(overLimit.domainWindows, 0);
  EXPECT_EQ(overLimit.found, 33);
  EXPECT_EQ(overLimit.ids, overLimitBaseline.ids);
  EXPECT_EQ(overLimit.found, overLimitBaseline.found);
  EXPECT_EQ(overLimit.facets, overLimitBaseline.facets);
}

TEST_F(SearchEngineTest, sparseConstantPullDispatchExcludesMultiFilterPlans) {
  CollectionHelper helper;
  indexSparseConstantDispatchDocs(helper);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), 1u);
  ASSERT_EQ(reader->segments()[0].maxDoc(), 1024);

  auto baseline = runSparseConstantDispatch(
      luxirNode->getSearchEngine(), "limit_s", true, true);
  auto actual = runSparseConstantDispatch(
      luxirNode->getSearchEngine(), "limit_s", false, true);
  EXPECT_EQ(actual.pullCollections, 0);
  EXPECT_GT(actual.domainWindows, 0);
  EXPECT_EQ(actual.ids, baseline.ids);
  EXPECT_EQ(actual.found, baseline.found);
  EXPECT_EQ(actual.facets, baseline.facets);
}

TEST_F(SearchEngineTest, sparseConstantPullDispatchLeavesMatchAllShortcutUntouched) {
  CollectionHelper helper;
  indexSparseConstantDispatchDocs(helper);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), 1u);
  ASSERT_EQ(reader->segments()[0].maxDoc(), 1024);

  auto actual = runSparseConstantDispatch(
      luxirNode->getSearchEngine(), {}, false);
  EXPECT_EQ(actual.pullCollections, 0);
  EXPECT_EQ(actual.found, 1024);
  int64_t facetTotal = 0;
  for (const auto& [group, count] : actual.facets) {
    unused(group);
    facetTotal += count;
  }
  EXPECT_EQ(facetTotal, actual.found);
}

TEST_F(SearchEngineTest, filterOnlyBulkAndConstantTopKMatchPassivePath) {
  CollectionHelper helper;
  for (int32_t segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int32_t local = 0; local < 24; local++) {
      int32_t doc = segment * 24 + local;
      docs.push_back(flatdoc(
          "id", "f" + std::to_string(doc),
          "keep_s", (doc % 4) == 1 ? "no" : "yes",
          "size_s", (doc % 3) == 0 ? "small" : "big",
          "group_s", "g" + std::to_string(doc % 3)));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  std::vector<std::string> deleted = {"f2", "f25", "f38"};
  helper.deleteByIds(deleted, UpdateMessage::COMMIT);
  ASSERT_GT(helper.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 1u);

  struct Result {
    std::vector<std::string> ids;
    std::optional<int64_t> found;
    std::map<std::string, int64_t> facets;
  };

  auto run = [&](bool passive, bool twoFilters, int64_t limit,
                 bool getNumber, bool withFacet) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs("q").allQuery().fields({"id"}).limit(limit);
    if (getNumber) topDocs.countLimit();
    topDocs.matchFilter("keep_s", "yes");
    if (twoFilters) topDocs.matchFilter("size_s", "big");
    if (withFacet) topDocs.facet("groups", "group_s").limit(-1);
    {
      TopDocsFilterFoldGuard guard(passive);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* docs = req->docList("q");
    EXPECT_NE(docs, nullptr);
    return Result{
      resultIds(*req, "q"),
      docs == nullptr ? std::optional<int64_t>{} : docs->found,
      withFacet ? resultFacetMap(*req, "q", "groups")
                : std::map<std::string, int64_t>{}
    };
  };

  for (bool twoFilters : {false, true}) {
    for (int64_t limit : {0, 10}) {
      for (bool getNumber : {false, true}) {
        bool withFacet = limit > 0 && getNumber;
        auto bulk = run(false, twoFilters, limit, getNumber, withFacet);
        auto pull = run(true, twoFilters, limit, getNumber, withFacet);
        EXPECT_EQ(bulk.ids, pull.ids);
        EXPECT_EQ(bulk.found, pull.found);
        EXPECT_EQ(bulk.facets, pull.facets);
        EXPECT_EQ(bulk.found.has_value(), getNumber);
        if (limit == 0) {
          EXPECT_TRUE(bulk.ids.empty());
        } else {
          EXPECT_EQ(bulk.ids.size(), 10u);
          EXPECT_EQ(std::find(bulk.ids.begin(), bulk.ids.end(), "f2"),
                    bulk.ids.end());
        }
        if (withFacet) {
          int64_t facetDomain = 0;
          for (const auto& [group, count] : bulk.facets) {
            unused(group);
            facetDomain += count;
          }
          ASSERT_TRUE(bulk.found.has_value());
          EXPECT_EQ(facetDomain, *bulk.found);
          EXPECT_GT(*bulk.found, (int64_t) bulk.ids.size());
        }
      }
    }
  }
}

TEST_F(SearchEngineTest, cachedFilterOnlyDocSetIsTopDocsFacetDomain) {
  constexpr std::string_view collection = "filter_docset_identity";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 16; doc++) {
    std::string selected = doc % 3 == 0 ? "no" : "yes";
    docs.push_back(flatdoc(
        "id", "d" + std::to_string(doc),
        "keep_zero_s", selected,
        "keep_top_s", selected,
        "body_w", doc % 2 == 0 ? "apple" : "pear",
        "group_s", "g" + std::to_string(doc % 2),
        "sub_s", "s" + std::to_string(doc % 4),
        "value_i", doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto cache = helper.getIndexWriter()->snapshots.readers.filterCache;

  struct Result {
    std::vector<std::string> ids;
    std::map<std::string, int64_t> facets;
    std::map<std::string, double> avgs;
    std::map<std::string, std::map<std::string, int64_t>> subFacets;
    int64_t found = 0;
    int64_t identities = 0;
    int64_t docSetDomains = 0;
    int64_t domainWindows = 0;
    int64_t exactWeightSkips = 0;
  };
  auto run = [&](std::string_view filterField, int64_t limit,
                 bool passive, bool nested) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").allQuery().countLimit()
        .fields({"id"}).limit(limit)
        .matchFilter(filterField, "yes");
    auto& facet = topDocs.facet("groups", "group_s").limit(-1);
    if (nested) {
      facet.avg("avg", "value_i");
      facet.facet("subs", "sub_s").limit(-1);
    }

    Result result;
    {
      SkipStatsGuard stats;
      TopDocsFilterFoldGuard fold(passive);
      req->execute(false);
      result.identities = SkipStats::filterDocSetIdentityCollections;
      result.docSetDomains = SkipStats::exactDomainDocSetCollections;
      result.domainWindows = SkipStats::bulkDomainWindowsFed;
      result.exactWeightSkips =
          SkipStats::cacheFirstExactDomainWeightSkips;
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    result.ids = resultIds(*req, "q");
    result.facets = resultFacetMap(*req, "q", "groups");
    result.found = req->getMatchCount("q");
    if (nested) {
      const auto* facetResult =
          req->docList("q")->ops.at("groups")->facetResult();
      const auto& groupIds =
          std::get<api::ColStr>(facetResult->bucket_ids->kind);
      const auto& avgs =
          std::get<api::ArrVal>(facetResult->ops.at("avg")->kind);
      const auto& subResults =
          std::get<api::ArrVal>(facetResult->ops.at("subs")->kind);
      for (size_t i = 0; i < groupIds.v.size(); i++) {
        std::string group(groupIds.v[i]);
        result.avgs[group] = avgs.v[i].asDouble();
        const auto& subFacet =
            std::get<api::FacetResult>(subResults.v[i].kind);
        const auto& subIds =
            std::get<api::ColStr>(subFacet.bucket_ids->kind);
        for (size_t j = 0; j < subIds.v.size(); j++) {
          result.subFacets[group][std::string(subIds.v[j])] =
              subFacet.counts[j];
        }
      }
    }
    return result;
  };

  const std::map<std::string, int64_t> expectedFacets{
      {"g0", 5}, {"g1", 5}};
  auto missZero = run("keep_zero_s", 0, false, false);
  EXPECT_EQ(0, missZero.identities);
  EXPECT_EQ(0, missZero.docSetDomains);
  EXPECT_GT(missZero.domainWindows, 0);
  auto buildZero = run("keep_zero_s", 0, false, false);
  EXPECT_EQ(0, buildZero.identities);
  EXPECT_GT(buildZero.docSetDomains, 0);
  auto beforeZeroHit = cache->counters();
  auto hitZero = run("keep_zero_s", 0, false, false);
  EXPECT_EQ(0, hitZero.identities);
  EXPECT_GT(hitZero.docSetDomains, 0);
  EXPECT_EQ(0, hitZero.domainWindows);
  EXPECT_EQ(1, hitZero.exactWeightSkips);
  EXPECT_GT(cache->counters().hits, beforeZeroHit.hits);
  EXPECT_EQ(10, hitZero.found);
  EXPECT_TRUE(hitZero.ids.empty());
  EXPECT_EQ(expectedFacets, hitZero.facets);
  EXPECT_EQ(missZero.found, hitZero.found);
  EXPECT_EQ(missZero.facets, hitZero.facets);

  auto missTop = run("keep_top_s", 4, false, true);
  EXPECT_EQ(0, missTop.identities);
  EXPECT_GT(missTop.domainWindows, 0);
  run("keep_top_s", 4, false, true);
  auto beforeTopHit = cache->counters();
  auto hitTop = run("keep_top_s", 4, false, true);
  EXPECT_EQ(0, hitTop.identities);
  EXPECT_GT(hitTop.docSetDomains, 0);
  EXPECT_EQ(0, hitTop.domainWindows);
  EXPECT_EQ(1, hitTop.exactWeightSkips);
  EXPECT_GT(cache->counters().hits, beforeTopHit.hits);
  EXPECT_EQ(10, hitTop.found);
  EXPECT_EQ((std::vector<std::string>{"d1", "d2", "d4", "d5"}),
            hitTop.ids);
  EXPECT_EQ(expectedFacets, hitTop.facets);
  EXPECT_DOUBLE_EQ(7.6, hitTop.avgs.at("g0"));
  EXPECT_DOUBLE_EQ(7.4, hitTop.avgs.at("g1"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"s0", 2}, {"s2", 3}}),
            hitTop.subFacets.at("g0"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"s1", 3}, {"s3", 2}}),
            hitTop.subFacets.at("g1"));
  EXPECT_EQ(missTop.ids, hitTop.ids);
  EXPECT_EQ(missTop.facets, hitTop.facets);
  EXPECT_EQ(missTop.avgs, hitTop.avgs);
  EXPECT_EQ(missTop.subFacets, hitTop.subFacets);

  auto passive = run("keep_top_s", 4, true, true);
  EXPECT_EQ(0, passive.identities);
  EXPECT_EQ(hitTop.ids, passive.ids);
  EXPECT_EQ(hitTop.found, passive.found);
  EXPECT_EQ(hitTop.facets, passive.facets);
  EXPECT_EQ(hitTop.avgs, passive.avgs);
  EXPECT_EQ(hitTop.subFacets, passive.subFacets);

  ASSERT_TRUE(helper.deleteById("d4", UpdateMessage::COMMIT).success);
  auto deleted = run("keep_top_s", 4, false, true);
  EXPECT_EQ(0, deleted.identities);
  EXPECT_EQ(9, deleted.found);
  EXPECT_EQ((std::vector<std::string>{"d1", "d2", "d5", "d7"}),
            deleted.ids);
  EXPECT_EQ((std::map<std::string, int64_t>{{"g0", 4}, {"g1", 5}}),
            deleted.facets);
}

TEST_F(SearchEngineTest, filterDocSetIdentityRejectsNonIdentityPlans) {
  constexpr std::string_view collection = "filter_docset_identity_guards";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 12; doc++) {
    docs.push_back(flatdoc(
        "id", "g" + std::to_string(doc),
        "keep_s", doc % 3 == 0 ? "no" : "yes",
        "even_s", doc % 2 == 0 ? "yes" : "no",
        "body_w", doc % 2 == 0 ? "apple" : "pear",
        "group_s", "only",
        "sort_i", 100 - doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto warm = [&](std::string_view field) {
    for (int i = 0; i < 3; i++) {
      auto req = localReq(luxirNode->getSearchEngine());
      req->collection(collection);
      // A scored query keeps the fold from collapsing to a lone filter
      // clause whose count is a constant df: constant-served requests never
      // execute, so they would not admit the filter into the cache.
      req->topDocs("q").countLimit().limit(0)
          .matchQuery("body_w", "apple")
          .matchFilter(field, "yes");
      req->execute(false);
      EXPECT_TRUE(req->ok()) << req->errorMsg();
    }
  };
  warm("keep_s");
  warm("even_s");
  auto cache = helper.getIndexWriter()->snapshots.readers.filterCache;

  auto run = [&](bool twoFilters, bool scoredQuery, bool fieldSort,
                 bool passive, bool disableFilterClause) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").countLimit().fields({"id"})
        .limit(fieldSort || scoredQuery ? 4 : 0);
    if (scoredQuery) {
      topDocs.matchQuery("body_w", "apple");
    } else {
      topDocs.allQuery();
    }
    topDocs.matchFilter("keep_s", "yes");
    if (twoFilters) {
      topDocs.matchFilter("even_s", "yes");
    }
    if (fieldSort) {
      qb::sort(topDocs, "sort_i", qb::ASC);
    }
    topDocs.facet("groups", "group_s").limit(-1);

    int64_t identities;
    int64_t docSetDomains;
    int64_t domainWindows;
    {
      SkipStatsGuard stats;
      TopDocsFilterFoldGuard fold(passive);
      FilterClauseCountGuard filterClause(disableFilterClause);
      req->execute(false);
      identities = SkipStats::filterDocSetIdentityCollections;
      docSetDomains = SkipStats::exactDomainDocSetCollections;
      domainWindows = SkipStats::bulkDomainWindowsFed;
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return std::tuple{
        req->getMatchCount("q"), resultIds(*req, "q"),
        identities, docSetDomains, domainWindows};
  };

  auto beforeTwoFilter = cache->counters();
  auto [twoFilterCount, twoFilterIds, twoFilterIdentities, twoFilterDomains,
        twoFilterWindows] = run(true, false, false, false, false);
  EXPECT_EQ(4, twoFilterCount);
  EXPECT_TRUE(twoFilterIds.empty());
  EXPECT_EQ(0, twoFilterIdentities);
  EXPECT_GT(twoFilterDomains, 0);
  EXPECT_EQ(0, twoFilterWindows);
  EXPECT_GE(cache->counters().hits - beforeTwoFilter.hits, 2);

  auto [queryCount, queryIds, queryIdentities, queryDomains, queryWindows] =
      run(false, true, false, false, false);
  EXPECT_EQ(4, queryCount);
  EXPECT_EQ((std::vector<std::string>{"g2", "g4", "g8", "g10"}),
            queryIds);
  EXPECT_EQ(0, queryIdentities);
  EXPECT_EQ(0, queryDomains);
  EXPECT_GT(queryWindows, 0);

  auto [sortedCount, sortedIds, sortedIdentities, sortedDomains,
        sortedWindows] =
      run(false, false, true, false, false);
  EXPECT_EQ(8, sortedCount);
  EXPECT_EQ((std::vector<std::string>{"g11", "g10", "g8", "g7"}),
            sortedIds);
  EXPECT_EQ(0, sortedIdentities);
  EXPECT_EQ(0, sortedDomains);
  unused(sortedWindows);

  auto [disabledCount, disabledIds, disabledIdentities, disabledDomains,
        disabledWindows] =
      run(false, false, false, false, true);
  EXPECT_EQ(8, disabledCount);
  EXPECT_TRUE(disabledIds.empty());
  EXPECT_EQ(0, disabledIdentities);
  EXPECT_GT(disabledDomains, 0);
  EXPECT_EQ(0, disabledWindows);

  auto [passiveCount, passiveIds, passiveIdentities, passiveDomains,
        passiveWindows] =
      run(false, false, false, true, false);
  EXPECT_EQ(8, passiveCount);
  EXPECT_TRUE(passiveIds.empty());
  EXPECT_EQ(0, passiveIdentities);
  EXPECT_GT(passiveDomains, 0);
  EXPECT_EQ(0, passiveWindows);

}

TEST_F(SearchEngineTest, limitZeroSubOpsIntersectQueryAndFilterDocSets) {
  constexpr std::string_view collection = "query_filter_docset_domain";
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 12; doc++) {
    docs.push_back(flatdoc(
        "id", "d" + std::to_string(doc),
        "body_w", doc % 2 == 0 ? "apple" : "pear",
        "keep_s", doc % 3 == 0 ? "no" : "yes",
        "low_s", doc < 9 ? "yes" : "no",
        "group_s", "g" + std::to_string(doc % 3)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto run = [&]() {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").matchQuery("body_w", "apple")
        .countLimit().limit(0)
        .matchFilter("keep_s", "yes")
        .matchFilter("low_s", "yes");
    topDocs.facet("groups", "group_s").limit(-1);
    int64_t docSetDomains;
    int64_t domainWindows;
    {
      SkipStatsGuard stats;
      req->execute(false);
      docSetDomains = SkipStats::exactDomainDocSetCollections;
      domainWindows = SkipStats::bulkDomainWindowsFed;
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return std::tuple{
        req->getMatchCount("q"), resultFacetMap(*req, "q", "groups"),
        docSetDomains, domainWindows};
  };

  auto first = run();
  auto second = run();
  auto beforeHit = helper.getIndexWriter()->snapshots.readers.filterCache->counters();
  auto [found, facets, docSetDomains, domainWindows] = run();
  EXPECT_EQ(3, found);
  EXPECT_EQ((std::map<std::string, int64_t>{{"g1", 1}, {"g2", 2}}),
            facets);
  EXPECT_GT(docSetDomains, 0);
  EXPECT_EQ(0, domainWindows);
  EXPECT_GE(helper.getIndexWriter()->snapshots.readers.filterCache->counters().hits
                - beforeHit.hits,
            3);
  EXPECT_EQ(std::get<0>(first), found);
  EXPECT_EQ(std::get<1>(first), facets);
  EXPECT_EQ(std::get<0>(second), found);
  EXPECT_EQ(std::get<1>(second), facets);

  auto runPrepared = [&](std::string_view lowValue) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->testForcePrepare = true;
    req->collection(collection);
    auto& topDocs = req->topDocs("q").countLimit().limit(0);
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {}, {}, {},
        {qb::match(topDocs.mr(), "body_w", "apple")});
    topDocs.matchFilter("low_s", lowValue);
    topDocs.facet("groups", "group_s").limit(-1);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req->getMatchCount("q");
  };

  runPrepared("yes");
  runPrepared("yes");
  runPrepared("yes");
  EXPECT_EQ(1, runPrepared("no"));

}

TEST_F(SearchEngineTest, topDocsFilterFoldAllPrepareAndDeletes) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "d1", "body_w", "apple", "keep_s", "yes", "group_s", "x"),
    flatdoc("id", "d2", "body_w", "apple", "keep_s", "no", "group_s", "x"),
    flatdoc("id", "d3", "body_w", "banana", "keep_s", "yes", "group_s", "y"),
    flatdoc("id", "d4", "body_w", "apple", "keep_s", "yes", "group_s", "y"),
  }, UpdateMessage::COMMIT);

  auto runAll = [&](bool filtered) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->collection("main");
    auto& cur = req->topDocs("q").allQuery().countLimit().fields({"id"}).limit(-1);
    if (filtered) cur.matchFilter("keep_s", "yes");
    cur.facet("groups", "group_s").limit(-1);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return std::pair{req->getMatchCount("q"), resultFacetMap(*req, "q", "groups")};
  };

  auto filteredAll = runAll(true);
  EXPECT_EQ(3, filteredAll.first);
  EXPECT_EQ((std::map<std::string, int64_t>{{"x", 1}, {"y", 2}}), filteredAll.second);
  auto unfilteredAll = runAll(false);
  EXPECT_EQ(4, unfilteredAll.first);
  EXPECT_EQ((std::map<std::string, int64_t>{{"x", 2}, {"y", 2}}), unfilteredAll.second);

  auto prepared = localReq(luxirNode->getSearchEngine());
  prepared->testForcePrepare = true;
  prepared->collection("main");
  auto& preparedCur = prepared->topDocs("q").matchQuery("body_w", "apple")
      .countLimit().fields({"id"}).limit(0).matchFilter("keep_s", "yes");
  preparedCur.facet("groups", "group_s").limit(-1);
  prepared->execute();
  ASSERT_OK(prepared);
  EXPECT_EQ(2, prepared->getMatchCount("q"));
  EXPECT_EQ((std::map<std::string, int64_t>{{"x", 1}, {"y", 1}}),
            resultFacetMap(*prepared, "q", "groups"));

  std::vector<std::string> deleted{"d1"};
  helper.deleteByIds(deleted, UpdateMessage::COMMIT);
  auto afterDelete = runAll(true);
  EXPECT_EQ(2, afterDelete.first);
  EXPECT_EQ((std::map<std::string, int64_t>{{"y", 2}}), afterDelete.second);
}

// Missing collection targets error cleanly and do not auto-create on reads.
TEST_F(SearchEngineTest, missingCollectionErrors) {
  std::string name = "search_engine_missing_collection";
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection(name);
  req->topDocs("q").allQuery();
  ExpectLog quiet("Search request rejected");
  req->execute();
  ASSERT_FALSE(req->responses.empty());
  EXPECT_NE(req->errorMsg().find("collection '" + name + "' does not exist"),
            std::string::npos) << req->errorMsg();
  EXPECT_THROW(luxirNode->getCollection(name), CollectionResolutionError);
}

TEST_F(SearchEngineTest, unsafeCollectionNameErrors) {
  // Search-time resolution is lookup-only on the hot path; a miss validates
  // the name so a name that cannot exist is the request's fault, not a
  // not-found, the same as on every other route.
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("../bad");
  req->topDocs("q").allQuery();
  ExpectLog quiet("Search request rejected");
  req->execute();
  ASSERT_FALSE(req->responses.empty());
  EXPECT_NE(req->errorMsg().find("collection '../bad' must start with a lowercase letter"),
            std::string::npos) << req->errorMsg();
  EXPECT_EQ("invalid_collection_name", req->errorCode());
  EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind());
}

TEST_F(SearchEngineTest, concurrentCreateCollectionExactlyOnce) {
  const std::string name = "concurrent_create_once_" + std::to_string(LuxirTest::rng_seed);
  constexpr int numThreads = 32;

  std::vector<std::shared_ptr<Collection>> collections(numThreads);
  std::vector<std::thread> threads;
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};

  threads.reserve(numThreads);
  for (int i = 0; i < numThreads; i++) {
    threads.emplace_back([&, i]() {
      ready.fetch_add(1);
      while (!start.load()) {
        std::this_thread::yield();
      }
      collections[i] = luxirNode->getOrCreateCollection(name);
    });
  }

  while (ready.load() != numThreads) {
    std::this_thread::yield();
  }
  start.store(true);

  for (auto& thread : threads) {
    thread.join();
  }

  ASSERT_NE(collections[0], nullptr);
  for (const auto& collection : collections) {
    EXPECT_EQ(collections[0], collection);
  }
  EXPECT_EQ(collections[0], luxirNode->getCollection(name));
}

namespace {

// Forces independent capture-scorer and count-only-bulk arrangements for
// parity runs.
class OldConstantShapeGuard {
  bool saved;

public:
  explicit OldConstantShapeGuard(bool old)
    : saved(TopDocsReq::disableConstantWindowCaptureForTests) {
    TopDocsReq::disableConstantWindowCaptureForTests = old;
  }
  ~OldConstantShapeGuard() {
    TopDocsReq::disableConstantWindowCaptureForTests = saved;
  }
};

// qax* matches i % 2 == 0, qbx* matches i % 3 == 0; the conjunction is
// i % 6 == 0. keep_s excludes every 30th doc from the filtered variants.
void indexConstantConjDocs(CollectionHelper& helper, int32_t segments) {
  constexpr int32_t kDocs = 240;
  int32_t perSegment = kDocs / segments;
  for (int32_t seg = 0; seg < segments; seg++) {
    std::vector<Doc> docs;
    for (int32_t i = seg * perSegment; i < (seg + 1) * perSegment; i++) {
      std::string body;
      if (i % 2 == 0) body += "qax" + std::to_string(i);
      if (i % 3 == 0) {
        body += (body.empty() ? "" : " ") + std::string("qbx") + std::to_string(i);
      }
      if (body.empty()) body = "filler";
      docs.push_back(flatdoc(
          "id", "d" + std::to_string(1000 + i),  // fixed width: id order == doc order
          "body_w", body,
          "keep_s", i % 30 == 0 ? "no" : "yes",
          "group_s", "g" + std::to_string(i % 3)));
    }
    auto result = helper.indexAll(docs, UpdateMessage::COMMIT);
    ASSERT_TRUE(result.success) << result.error_message;
  }
}

void indexMultiTermDenseRouteDocs(CollectionHelper& helper) {
  std::vector<Doc> docs;
  docs.reserve(DocsEnumMeta::L1_DOCS);
  for (int32_t i = 0; i < DocsEnumMeta::L1_DOCS; i++) {
    docs.push_back(flatdoc(
        "id", "d" + std::to_string(10000 + i),
        "body_w", (i & 1) == 0 ? "qax qcommon" : "other qcommon",
        "dense_s", i % 17 == 0 ? "no" : "yes",
        "sparse_s", i % 1024 == 0 ? "yes" : "no",
        "sort_i", (int64_t) ((i * 7919) % DocsEnumMeta::L1_DOCS)));
  }
  auto result = helper.indexAll(docs, UpdateMessage::COMMIT);
  ASSERT_TRUE(result.success) << result.error_message;
}

struct ConstantTopKRun {
  std::vector<std::string> ids;
  std::map<std::string, float> scores;
  std::map<std::string, int64_t> facets;
  int64_t found = 0;
  int64_t captures = 0;
};

ConstantTopKRun runConstantConjTopK(SearchEngine& engine, int64_t limit,
                                    bool oldShape, bool withScores,
                                    bool withFilter, bool withFacet) {
  auto req = localReq(engine);
  req->collection("main");
  auto& topDocs = req->topDocs("q")
      .exprQuery("body_w:qax* AND body_w:qbx*")
      .countLimit().fields({"id"}).limit(limit);
  if (withScores) topDocs.getScores();
  if (withFilter) topDocs.matchFilter("keep_s", "yes");
  if (withFacet) topDocs.facet("groups", "group_s").limit(-1);

  ConstantTopKRun run;
  {
    SkipStatsGuard stats;
    WholeMembershipPlanGuard wholeGuard(true);
    OldConstantShapeGuard shape(oldShape);
    req->execute(false);
    run.captures = SkipStats::constantWindowCaptures;
  }
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  run.ids = resultIds(*req, "q");
  if (withScores) run.scores = resultScoreMap(*req, "q");
  if (withFacet) run.facets = resultFacetMap(*req, "q", "groups");
  run.found = req->getMatchCount("q");
  return run;
}

// Doc-order expectations computed from the corpus definition.
std::vector<std::string> expectedConstantFirstK(int64_t k, bool withFilter) {
  std::vector<std::string> ids;
  for (int32_t i = 0; i < 240 && (int64_t) ids.size() < k; i += 6) {
    if (withFilter && i % 30 == 0) continue;
    ids.push_back("d" + std::to_string(1000 + i));
  }
  return ids;
}

int64_t expectedConstantMatches(bool withFilter) {
  int64_t count = 0;
  for (int32_t i = 0; i < 240; i += 6) {
    if (withFilter && i % 30 == 0) continue;
    count++;
  }
  return count;
}

void expectConstantTopKShapes(SearchEngine& engine) {
  struct Shape {
    int64_t limit;
    bool withScores, withFilter, withFacet;
  };
  // limit 4: the capture window overshoots K. limit 1000: matches run out
  // before K, so the count phase is a no-op.
  for (auto [limit, withScores, withFilter, withFacet] :
       {Shape{4, false, false, false}, Shape{4, true, false, false},
        Shape{4, false, true, false}, Shape{4, true, false, true},
        Shape{4, false, true, true}, Shape{1000, false, false, false},
        Shape{1000, true, true, true}}) {
    SCOPED_TRACE("limit=" + std::to_string(limit)
                 + " scores=" + std::to_string(withScores)
                 + " filter=" + std::to_string(withFilter)
                 + " facet=" + std::to_string(withFacet));
    auto fresh = runConstantConjTopK(engine, limit, false,
                                     withScores, withFilter, withFacet);
    auto old = runConstantConjTopK(engine, limit, true,
                                   withScores, withFilter, withFacet);
    // Filtered requests route through the filter-specific collection paths,
    // not the constant window-capture branch.
    if (!withFilter) {
      EXPECT_GT(fresh.captures, 0);
    }
    EXPECT_EQ(0, old.captures);
    EXPECT_EQ(old.ids, fresh.ids);
    EXPECT_EQ(old.facets, fresh.facets);
    EXPECT_EQ(old.found, fresh.found);
    expectSameScoreMap(old.scores, fresh.scores);

    EXPECT_EQ(expectedConstantMatches(withFilter), fresh.found);
    EXPECT_EQ(expectedConstantFirstK(limit, withFilter), fresh.ids);
    if (withScores) {
      ASSERT_FALSE(fresh.scores.empty());
      float constant = fresh.scores.begin()->second;
      for (auto& [id, score] : fresh.scores) {
        EXPECT_EQ(constant, score) << id;
      }
    }
  }
}

}  // namespace

TEST_F(SearchEngineTest, constantTopKWindowCaptureSingleSegment) {
  CollectionHelper helper;
  indexConstantConjDocs(helper, 1);
  expectConstantTopKShapes(helper.getSearchEngine());
}

TEST_F(SearchEngineTest, constantTopKWindowCaptureMultiSegment) {
  CollectionHelper helper;
  indexConstantConjDocs(helper, 3);
  expectConstantTopKShapes(helper.getSearchEngine());
}

TEST_F(SearchEngineTest, filteredConstantTopKLimitOnly) {
  CollectionHelper helper;
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  for (int32_t seg = 0; seg < 3; seg++) {
    std::vector<Doc> docs;
    for (int32_t i = seg * 120; i < (seg + 1) * 120; i++) {
      docs.push_back(flatdoc("id", std::to_string(i),
          "body_w", i % 6 == 0 ? "a d" : i % 2 == 0 ? "a" : "d",
          "group_s", "g" + std::to_string((i / 12) % 7)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (bool passive : {false, true}) {
    TopDocsFilterFoldGuard fold(passive);
    for (bool pull : {false, true}) {
      for (bool collapsed : {false, true}) {
        for (int32_t parallel : {1, -1}) {
          SCOPED_TRACE(testing::PrintToString(std::make_tuple(passive, pull, collapsed, parallel)));
          std::vector<std::string> expected;
          for (bool count : {true, false}) {
            auto req = localReq(helper.getSearchEngine());
            parseQueryRequest(std::string(R"({"query":"*:*","fields":["id"],"limit":4,"offset":1,"filter":[")")
                + (pull ? R"(body_w:\"a d\")" : "body_w:a AND body_w:d")
                + R"("],"count_limit":)" + (count ? "-1" : "0")
                + (collapsed ? R"(,"collapse":"group_s")" : "") + "}",
                req->rawRequest(), req->mr);
            req->collection("main");
            {
              SkipStatsScope stats;
              SkipStats::enabled = parallel == 1;
              req->execute(parallel);
              ASSERT_OK(req);
              if (parallel == 1) {
                // The first segment fills the page, which settles the others;
                // a collapsed page keeps reading.
                EXPECT_EQ(count ? 0 : collapsed ? 3 : 1,
                          SkipStats::constantLimitOnlyCollections);
                EXPECT_EQ(!count && !collapsed ? 2 : 0,
                          SkipStats::constantSettledSegments);
                if (!passive && !count) {
                  EXPECT_EQ(!pull && !collapsed ? 1 : 0,
                            SkipStats::constantWindowCaptures);
                }
              }
            }
            EXPECT_EQ(count, req->docList()->found.has_value());
            if (count) {
              EXPECT_EQ(collapsed ? 7 : 60, req->getMatchCount());
              expected = resultIds(*req, "q");
              ASSERT_EQ(4u, expected.size());
            } else EXPECT_EQ(expected, resultIds(*req, "q"));
          }
        }
      }
    }
  }
}

TEST_F(SearchEngineTest, filteredMultiTermCountExpandsOncePerSegment) {
  CollectionHelper helper;
  constexpr int32_t kSegments = 3;
  indexConstantConjDocs(helper, kSegments);

  struct Run {
    int64_t found;
    int64_t rejected;
    int64_t wrapperRoute;
    int64_t unknownIsland;
    int64_t expansions;
  };
  auto run = [&](bool filtered) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs("q").exprQuery("body_w:qax*")
        .countLimit().limit(0);
    if (filtered) {
      topDocs.matchFilter("keep_s", "yes");
    }
    SkipStatsGuard stats;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::bulkBuiltThenRejected,
      SkipStats::bulkBuiltThenRejectedWrapperRoute,
      SkipStats::conjPlanUnknownIsland,
      SkipStats::multitermExpansions,
    };
  };

  Run filtered = run(true);
  EXPECT_EQ(112, filtered.found);
  EXPECT_EQ(0, filtered.rejected);
  EXPECT_EQ(0, filtered.wrapperRoute);
  EXPECT_EQ(0, filtered.unknownIsland);
  EXPECT_EQ(kSegments, filtered.expansions);

  Run unfiltered = run(false);
  EXPECT_EQ(120, unfiltered.found);
  EXPECT_EQ(0, unfiltered.rejected);
  EXPECT_EQ(0, unfiltered.wrapperRoute);
  EXPECT_EQ(0, unfiltered.unknownIsland);
  EXPECT_EQ(kSegments, unfiltered.expansions);
}

TEST_F(SearchEngineTest, filteredMultiTermDenseCountUsesWindowFill) {
  CollectionHelper helper;
  indexMultiTermDenseRouteDocs(helper);

  struct CountRun {
    int64_t found;
    int64_t rejected;
    int64_t denseWindows;
    int64_t countFallbacks;
  };
  auto runCount = [&](std::string_view filterField, bool disableDenseFill) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs("q").exprQuery("body_w:qax*")
        .countLimit().limit(0);
    topDocs.matchFilter(filterField, "yes");
    SkipStatsGuard stats;
    {
      MultiTermDenseFillGuard denseFillGuard(disableDenseFill);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return CountRun{
      req->getMatchCount("q"),
      SkipStats::bulkBuiltThenRejected,
      SkipStats::conjDenseCountWindows,
      SkipStats::conjCountFallbacks,
    };
  };

  CountRun dense = runCount("dense_s", false);
  CountRun denseOracle = runCount("dense_s", true);
  EXPECT_EQ(denseOracle.found, dense.found);
  EXPECT_EQ(0, dense.rejected);
  EXPECT_GT(dense.denseWindows, 0);
  EXPECT_EQ(0, dense.countFallbacks);
  EXPECT_EQ(0, denseOracle.denseWindows);

  CountRun sparse = runCount("sparse_s", false);
  CountRun sparseOracle = runCount("sparse_s", true);
  EXPECT_EQ(sparseOracle.found, sparse.found);
  EXPECT_EQ(0, sparse.rejected);
  EXPECT_EQ(0, sparse.denseWindows);
}

TEST_F(SearchEngineTest, filteredMultiTermFieldSortUsesWindowBulk) {
  CollectionHelper helper;
  indexMultiTermDenseRouteDocs(helper);

  struct SortRun {
    std::vector<std::string> ids;
    int64_t bulkCollections;
    int64_t builtThenRejected;
    int64_t sortMatchWindowRejects;
  };
  auto runSort = [&](bool disableDenseFill) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs("q").exprQuery("body_w:qax*")
        .fields({"id"}).limit(25);
    topDocs.matchFilter("dense_s", "yes");
    qb::sort(topDocs, "sort_i", qb::ASC);
    SkipStatsGuard stats;
    {
      MultiTermDenseFillGuard denseFillGuard(disableDenseFill);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return SortRun{
      resultIds(*req, "q"),
      SkipStats::fieldSortBulkCollections,
      SkipStats::bulkBuiltThenRejected,
      SkipStats::bulkBuiltThenRejectedSortMatchWindow,
    };
  };

  SortRun sorted = runSort(false);
  SortRun sortedOracle = runSort(true);
  EXPECT_EQ(sortedOracle.ids, sorted.ids);
  EXPECT_EQ(1, sorted.bulkCollections);
  EXPECT_EQ(0, sorted.builtThenRejected);
  EXPECT_EQ(0, sorted.sortMatchWindowRejects);
  EXPECT_EQ(1, sorted.bulkCollections + sorted.sortMatchWindowRejects);
  EXPECT_EQ(0, sortedOracle.bulkCollections);
  EXPECT_EQ(0, sortedOracle.builtThenRejected);
  EXPECT_EQ(0, sortedOracle.sortMatchWindowRejects);
}

TEST_F(SearchEngineTest, conjunctionPlanFillsOptionalMultiTermMemo) {
  CollectionHelper helper;
  indexConstantConjDocs(helper, 1);

  struct Run {
    int64_t found;
    int64_t unknownIsland;
    int64_t expansions;
  };
  auto run = [&](bool disableFilterFold) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs("q").countLimit().limit(0);
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {},
        {qb::match(topDocs.mr(), "body_w", "filler"),
         qb::prefix(topDocs.mr(), "body_w", "qax")},
        {}, {}, 1);
    topDocs.matchFilter("keep_s", "yes");
    SkipStatsGuard stats;
    {
      TopDocsFilterFoldGuard foldGuard(disableFilterFold);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::conjPlanUnknownIsland,
      SkipStats::multitermExpansions,
    };
  };

  Run planned = run(false);
  Run disabledIdentity = run(true);
  EXPECT_EQ(disabledIdentity.found, planned.found);
  EXPECT_EQ(0, planned.unknownIsland);
  EXPECT_EQ(0, disabledIdentity.unknownIsland);
  EXPECT_EQ(1, planned.expansions);
  EXPECT_EQ(1, disabledIdentity.expansions);
}

TEST_F(SearchEngineTest, filteredPhraseCountRetiresPhraseIsland) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(
      {flatdoc("id", "1", "body_w", "quick fox", "keep_s", "yes"),
       flatdoc("id", "2", "body_w", "quick brown fox", "keep_s", "yes"),
       flatdoc("id", "3", "body_w", "quick fox", "keep_s", "no")},
      UpdateMessage::COMMIT).success);

  struct Run {
    int64_t found;
    int64_t island;
    int64_t phraseIsland;
    int64_t multiTermIsland;
    int64_t numericGeoIsland;
    int64_t otherIsland;
  };
  auto run = [&](bool disableShapes) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    auto& topDocs = req->topDocs("q").countLimit().limit(0);
    topDocs.rawQuery() =
        qb::phraseWords(topDocs.mr(), "body_w", {"quick", "fox"});
    topDocs.matchFilter("keep_s", "yes");
    SkipStatsGuard stats;
    {
      PhraseShapeGuard shapeGuard(disableShapes);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::conjPlanUnknownIsland,
      SkipStats::conjPlanUnknownIslandPhrase,
      SkipStats::conjPlanUnknownIslandMultiTerm,
      SkipStats::conjPlanUnknownIslandNumericGeo,
      SkipStats::conjPlanUnknownIslandOther,
    };
  };

  Run oracle = run(true);
  Run planned = run(false);
  EXPECT_EQ(oracle.found, planned.found);
  EXPECT_EQ(1, planned.found);
  EXPECT_EQ(0, oracle.island);
  EXPECT_EQ(0, oracle.phraseIsland);
  EXPECT_EQ(0, planned.island);
  EXPECT_EQ(0, planned.phraseIsland);
  EXPECT_EQ(0, planned.multiTermIsland);
  EXPECT_EQ(0, planned.numericGeoIsland);
  EXPECT_EQ(0, planned.otherIsland);
}

TEST_F(SearchEngineTest, filteredNumericCountRetiresNumericIsland) {
  constexpr std::string_view collection = "numeric_shape_island";
  constexpr int32_t N = 2 * DocsEnumMeta::L1_DOCS + 257;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  SchemaBuilder schema;
  auto& range = schema.field("range_i");
  range.type = api::FieldDef::FieldClass::INT;
  range.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  docs.reserve(N);
  for (int32_t doc = 0; doc < N; doc++) {
    docs.push_back(flatdoc(
        "id", "numeric_shape_" + std::to_string(doc),
        "body_w", "alpha", "range_i", doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Run {
    int64_t found;
    int64_t island;
    int64_t numericGeoIsland;
    int64_t denseWindows;
    int64_t pointsArms;
    int64_t complementArms;
    int64_t zoneArms;
    int64_t sparseVerifyArms;
    std::array<int64_t, 11> bulkRejects;
  };
  auto run = [&](bool disableShapes) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").matchQuery("body_w", "alpha")
        .countLimit().limit(0);
    appendRawFilter(topDocs, qb::range(
        topDocs.mr(), "range_i", qb::valI64(topDocs.mr(), 0), nullptr,
        qb::valI64(topDocs.mr(), N / 2 - 1), nullptr));
    SkipStatsGuard stats;
    {
      NumericRangeShapeGuard shapeGuard(disableShapes);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::conjPlanUnknownIsland,
      SkipStats::conjPlanUnknownIslandNumericGeo,
      SkipStats::conjDenseCountWindows,
      SkipStats::numericPredicatePointsArms,
      SkipStats::numericPredicateComplementArms,
      SkipStats::numericPredicateZoneArms,
      SkipStats::numericPredicateSparseVerifyArms,
      {
        SkipStats::bulkBuiltThenRejected,
        SkipStats::bulkBuiltThenRejectedWrapperRoute,
        SkipStats::bulkBuiltThenRejectedMandOptTwoPhase,
        SkipStats::bulkBuiltThenRejectedMaxScoreProhibited,
        SkipStats::bulkBuiltThenRejectedFilterAttach,
        SkipStats::bulkBuiltThenRejectedFilteredDisj,
        SkipStats::bulkBuiltThenRejectedExactMandOpt,
        SkipStats::bulkBuiltThenRejectedFilteredScored,
        SkipStats::bulkBuiltThenRejectedFilterOnly,
        SkipStats::bulkBuiltThenRejectedSortMatchWindow,
        SkipStats::bulkBuiltThenRejectedExactComposition,
      },
    };
  };

  Run oracle = run(true);
  Run planned = run(false);
  EXPECT_EQ(oracle.found, planned.found);
  EXPECT_EQ(N / 2, planned.found);
  EXPECT_EQ(0, oracle.island);
  EXPECT_EQ(0, oracle.numericGeoIsland);
  EXPECT_EQ(0, planned.island);
  EXPECT_EQ(0, planned.numericGeoIsland);
  EXPECT_GT(planned.denseWindows, 0);
  // CONTIG points emit word runs and settle the unaligned boundary without
  // testing values from a crossing column leaf.
  EXPECT_GT(planned.pointsArms, 0);
  EXPECT_EQ(0, planned.complementArms);
  EXPECT_EQ(0, planned.zoneArms);
  EXPECT_EQ(0, planned.sparseVerifyArms);
  EXPECT_EQ(oracle.pointsArms, planned.pointsArms);
  EXPECT_EQ(oracle.complementArms, planned.complementArms);
  EXPECT_EQ(oracle.zoneArms, planned.zoneArms);
  EXPECT_EQ(oracle.sparseVerifyArms, planned.sparseVerifyArms);
  for (size_t i = 0; i < planned.bulkRejects.size(); i++) {
    EXPECT_LE(planned.bulkRejects[i], oracle.bulkRejects[i])
        << "counter=" << i;
  }
}

TEST_F(SearchEngineTest,
       exhaustiveNumericCountAndFieldSortMaterializeDensePoints) {
  constexpr std::string_view collection = "numeric_count_consumption";
  constexpr int32_t N = 2 * DocsEnumMeta::L1_DOCS + 257;
  constexpr int64_t hi = (int64_t) N * 4 / 5 - 1;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  SchemaBuilder schema;
  auto& range = schema.field("range_i");
  range.type = api::FieldDef::FieldClass::INT;
  range.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  docs.reserve(N);
  int64_t expected = 0;
  for (int32_t doc = 0; doc < N; doc++) {
    bool alpha = (doc & 1) == 0;
    expected += alpha && doc <= hi;
    docs.push_back(flatdoc(
        "id", "numeric_use_" + std::to_string(doc),
        "body_w", alpha ? "alpha" : "other", "range_i", doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Run {
    int64_t found;
    std::vector<std::string> ids;
    int64_t island;
    int64_t pointsArms;
    int64_t complementArms;
    int64_t sparseVerifyArms;
    int64_t fieldSortBulkCollections;
  };
  auto run = [&](bool fieldSort, bool disableShapes) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").matchQuery("body_w", "alpha")
        .countLimit();
    if (fieldSort) {
      topDocs.fields({"id"}).limit(25);
      qb::sort(topDocs, "range_i", qb::ASC);
    } else {
      topDocs.limit(0);
    }
    appendRawFilter(topDocs, qb::range(
        topDocs.mr(), "range_i", qb::valI64(topDocs.mr(), 0), nullptr,
        qb::valI64(topDocs.mr(), hi), nullptr));
    SkipStatsGuard stats;
    {
      NumericRangeShapeGuard shapeGuard(disableShapes);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"), resultIds(*req, "q"),
      SkipStats::conjPlanUnknownIslandNumericGeo,
      SkipStats::numericPredicatePointsArms,
      SkipStats::numericPredicateComplementArms,
      SkipStats::numericPredicateSparseVerifyArms,
      SkipStats::fieldSortBulkCollections,
    };
  };

  Run count = run(false, false);
  Run countShapesDisabled = run(false, true);
  EXPECT_EQ(expected, count.found);
  EXPECT_EQ(count.found, countShapesDisabled.found);
  EXPECT_GT(count.pointsArms + count.complementArms, 0);
  EXPECT_EQ(0, count.sparseVerifyArms);
  EXPECT_EQ(0, count.island);
  EXPECT_GT(countShapesDisabled.pointsArms
                   + countShapesDisabled.complementArms, 0);
  EXPECT_EQ(0, countShapesDisabled.sparseVerifyArms);
  EXPECT_EQ(0, countShapesDisabled.island);

  Run sorted = run(true, false);
  Run sortedShapesDisabled = run(true, true);
  EXPECT_EQ(expected, sorted.found);
  EXPECT_EQ(sorted.found, sortedShapesDisabled.found);
  EXPECT_EQ(sorted.ids, sortedShapesDisabled.ids);
  EXPECT_EQ(25u, sorted.ids.size());
  EXPECT_GT(sorted.pointsArms + sorted.complementArms, 0);
  EXPECT_EQ(0, sorted.sparseVerifyArms);
  EXPECT_GT(sorted.fieldSortBulkCollections, 0);
}

TEST_F(SearchEngineTest,
       exhaustiveNumericCountVerificationIgnoresUnconsumedSpan) {
  constexpr std::string_view collection = "numeric_count_lead_exposure";
  constexpr int32_t N = 2 * DocsEnumMeta::L1_DOCS + 257;
  constexpr int64_t hi = (int64_t) N * 4 / 5 - 1;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  SchemaBuilder schema;
  auto& range = schema.field("range_i");
  range.type = api::FieldDef::FieldClass::INT;
  range.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  docs.reserve(N);
  int64_t expected = 0;
  for (int32_t doc = 0; doc < N; doc++) {
    // A tiny candidate set should use verification even when a window fill
    // would touch the whole segment. Keep the fixture on the dense count
    // route to exercise candidate-only consumption within a window producer.
    bool first = doc % 10000 == 0;
    bool second = doc % 10001 == 0;
    expected += first && second && doc <= hi;
    std::string body;
    if (first) body += "moderate_a ";
    if (second) body += "moderate_b";
    if (body.empty()) body = "other";
    docs.push_back(flatdoc(
        "id", "numeric_exposure_" + std::to_string(doc),
        "body_w", body, "range_i", doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Run {
    int64_t found;
    int64_t denseWindows;
    int64_t pointsArms;
    int64_t complementArms;
    int64_t sparseVerifyArms;
  };
  auto run = [&](int64_t spanScale) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").countLimit().limit(0);
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(),
        {qb::match(topDocs.mr(), "body_w", "moderate_a"),
         qb::match(topDocs.mr(), "body_w", "moderate_b")});
    appendRawFilter(topDocs, qb::range(
        topDocs.mr(), "range_i", qb::valI64(topDocs.mr(), 0), nullptr,
        qb::valI64(topDocs.mr(), hi), nullptr));
    WindowFillSpanScaleGuard spanScaleGuard(spanScale);
    CountDenseThresholdGuard denseThresholdGuard(N);
    SkipStatsGuard stats;
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::conjDenseCountWindows,
      SkipStats::numericPredicatePointsArms,
      SkipStats::numericPredicateComplementArms,
      SkipStats::numericPredicateSparseVerifyArms,
    };
  };

  Run scaled = run(BooleanQuery::WINDOW_FILL_SPAN_SCALE);
  Run maxDocLike = run(N);
  EXPECT_EQ(expected, scaled.found);
  EXPECT_EQ(scaled.found, maxDocLike.found);
  EXPECT_GT(scaled.denseWindows, 0);
  EXPECT_EQ(0, scaled.pointsArms + scaled.complementArms);
  EXPECT_GT(scaled.sparseVerifyArms, 0);
  EXPECT_GT(maxDocLike.denseWindows, 0);
  EXPECT_EQ(0, maxDocLike.pointsArms + maxDocLike.complementArms);
  EXPECT_GT(maxDocLike.sparseVerifyArms, 0);
}

TEST_F(SearchEngineTest,
       exhaustiveNumericUnionCountUsesGroupExposure) {
  constexpr std::string_view collection = "numeric_count_group_exposure";
  constexpr int32_t N = 2 * DocsEnumMeta::L1_DOCS + 257;
  constexpr int64_t hi = (int64_t) N * 4 / 5 - 1;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  SchemaBuilder schema;
  auto& range = schema.field("range_i");
  range.type = api::FieldDef::FieldClass::INT;
  range.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  docs.reserve(N);
  int64_t expected = 0;
  for (int32_t doc = 0; doc < N; doc++) {
    bool left = doc % 4 == 0;
    bool right = doc % 4 == 1;
    expected += (left || right) && doc <= hi;
    std::string body = left ? "union_a" : right ? "union_b" : "other";
    docs.push_back(flatdoc(
        "id", "numeric_group_" + std::to_string(doc),
        "body_w", body, "range_i", doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Run {
    int64_t found;
    int64_t pointsArms;
    int64_t complementArms;
    int64_t sparseVerifyArms;
  };
  auto run = [&](bool disableShapes) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").countLimit().limit(0);
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(), {},
        {qb::match(topDocs.mr(), "body_w", "union_a"),
         qb::match(topDocs.mr(), "body_w", "union_b")},
        {},
        {qb::range(
            topDocs.mr(), "range_i", qb::valI64(topDocs.mr(), 0),
            nullptr, qb::valI64(topDocs.mr(), hi), nullptr)},
        1);
    SkipStatsGuard stats;
    {
      NumericRangeShapeGuard shapeGuard(disableShapes);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::numericPredicatePointsArms,
      SkipStats::numericPredicateComplementArms,
      SkipStats::numericPredicateSparseVerifyArms,
    };
  };

  Run planned = run(false);
  Run shapesDisabled = run(true);
  EXPECT_EQ(expected, planned.found);
  EXPECT_EQ(planned.found, shapesDisabled.found);
  EXPECT_GT(planned.pointsArms + planned.complementArms, 0);
  EXPECT_EQ(0, planned.sparseVerifyArms);
  EXPECT_GT(shapesDisabled.pointsArms
                + shapesDisabled.complementArms, 0);
  EXPECT_EQ(0, shapesDisabled.sparseVerifyArms);
}

TEST_F(SearchEngineTest,
       exhaustiveNumericNegatedCountUsesPositiveExposure) {
  constexpr std::string_view collection = "numeric_count_negated_exposure";
  constexpr int32_t N = 2 * DocsEnumMeta::L1_DOCS + 257;
  constexpr int64_t hi = (int64_t) N * 4 / 5 - 1;
  CollectionHelper helper(collection);
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  SchemaBuilder schema;
  auto& range = schema.field("range_i");
  range.type = api::FieldDef::FieldClass::INT;
  range.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());

  std::vector<Doc> docs;
  docs.reserve(N);
  int64_t expected = 0;
  for (int32_t doc = 0; doc < N; doc++) {
    bool dense = (doc & 1) == 0;
    expected += dense && doc > hi;
    docs.push_back(flatdoc(
        "id", "numeric_negated_" + std::to_string(doc),
        "body_w", dense ? "dense" : "other", "range_i", doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  struct Run {
    int64_t found;
    int64_t pointsArms;
    int64_t complementArms;
    int64_t sparseVerifyArms;
  };
  auto run = [&](bool disableShapes) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(collection);
    auto& topDocs = req->topDocs("q").countLimit().limit(0);
    topDocs.rawQuery() = qb::boolean(
        topDocs.mr(),
        {qb::match(topDocs.mr(), "body_w", "dense")}, {},
        {qb::range(
            topDocs.mr(), "range_i", qb::valI64(topDocs.mr(), 0),
            nullptr, qb::valI64(topDocs.mr(), hi), nullptr)});
    SkipStatsGuard stats;
    {
      NumericRangeShapeGuard shapeGuard(disableShapes);
      req->execute(false);
    }
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return Run{
      req->getMatchCount("q"),
      SkipStats::numericPredicatePointsArms,
      SkipStats::numericPredicateComplementArms,
      SkipStats::numericPredicateSparseVerifyArms,
    };
  };

  Run planned = run(false);
  Run shapesDisabled = run(true);
  EXPECT_EQ(expected, planned.found);
  EXPECT_EQ(planned.found, shapesDisabled.found);
  EXPECT_GT(planned.pointsArms + planned.complementArms, 0);
  EXPECT_EQ(0, planned.sparseVerifyArms);
  EXPECT_GT(shapesDisabled.pointsArms
                + shapesDisabled.complementArms, 0);
  EXPECT_EQ(0, shapesDisabled.sparseVerifyArms);
}


TEST_F(SearchEngineTest, offsetRankedPages) {
  CollectionHelper helper;
  for (int i = 0; i < 11; i++) {
    std::string body = "apple";
    for (int j = 0; j < i; j++) body += " pear";
    helper.index(flatdoc("id", std::to_string(i), "body_w", body,
                        "rank_i", (int64_t)(10 - i)),
                 i == 5 ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT);
  }
  helper.commit();

  for (bool fieldSort : {false, true}) {
    auto run = [&](int64_t offset, int64_t limit, bool count) {
      auto req = localReq(helper.getSearchEngine());
      auto& q = req->collection("main").topDocs("q")
          .matchQuery("body_w", "apple").fields({"id"}).getScores()
          .offset(offset).limit(limit).countLimit(count ? -1 : 0);
      if (fieldSort) qb::sort(q, "rank_i", qb::ASC);
      req->execute();
      EXPECT_TRUE(req->ok()) << req->toString();
      return req;
    };
    auto all = run(0, 100, true);
    auto expected = resultIds(*all, "q");
    ASSERT_EQ(11u, expected.size());
    for (bool count : {false, true}) {
      std::vector<std::string> pages;
      for (int64_t offset = 0; offset < 11; offset += 3) {
        auto page = run(offset, 3, count);
        ASSERT_OK(page);
        EXPECT_EQ(offset, page->docList()->offset);
        EXPECT_EQ(count ? std::optional<int64_t>(11) : std::nullopt,
                  page->docList()->found);
        auto ids = resultIds(*page, "q");
        pages.insert(pages.end(), ids.begin(), ids.end());
        auto scores = resultScoreMap(*page, "q");
        auto allScores = resultScoreMap(*all, "q");
        for (auto& [id, score] : scores) EXPECT_FLOAT_EQ(allScores.at(id), score);
      }
      EXPECT_EQ(expected, pages);
    }
    auto remaining = run(3, -1, true);
    EXPECT_EQ((std::vector<std::string>(expected.begin() + 3, expected.end())),
              resultIds(*remaining, "q"));
    auto clamped = run(3, INT64_MAX, true);
    EXPECT_EQ(resultIds(*remaining, "q"), resultIds(*clamped, "q"));
    for (auto [offset, limit] : std::array<std::pair<int64_t, int64_t>, 4>{
             {{11, 2}, {15, 2}, {INT64_MAX, INT64_MAX}, {3, 0}}}) {
      auto empty = run(offset, limit, true);
      ASSERT_OK(empty);
      ASSERT_EQ(1u, empty->responses.size());
      EXPECT_EQ(11, empty->docList()->found.value_or(-1));
      EXPECT_EQ(offset, empty->docList()->offset);
      EXPECT_EQ(0, empty->docList()->row_count);
      EXPECT_FALSE(empty->docList()->more);
      EXPECT_FALSE(empty->responses[0]->proto.more);
    }
  }
}

TEST_F(SearchEngineTest, offsetStreamingBatches) {
  CollectionHelper helper;
  for (int i = 0; i < 10; i++) {
    helper.index(flatdoc("id", std::to_string(i), "rank_i", (int64_t)i));
  }
  helper.commit();
  auto req = localReq(helper.getSearchEngine());
  auto& q = req->collection("main").topDocs("q").allQuery().fields({"id"})
      .offset(3).limit(5).batchSize(2).countLimit();
  qb::sort(q, "rank_i", qb::ASC);
  req->execute();
  ASSERT_OK(req);
  ASSERT_EQ(3u, req->responses.size());
  for (int i = 0; i < 3; i++) {
    const auto& resp = req->responses[i]->proto;
    const auto& docs = *resp.ops.at("q")->docList();
    EXPECT_EQ(3 + 2 * i, docs.offset);
    EXPECT_EQ(i == 2 ? 1 : 2, docs.row_count);
    EXPECT_EQ(i != 2, docs.more);
    EXPECT_EQ(i != 2, resp.more);
    EXPECT_EQ(10, docs.found.value_or(-1));
    const auto& ids = std::get<api::ColStr>(docs.columns.at("id").kind).v;
    for (int j = 0; j < docs.row_count; j++) {
      EXPECT_EQ(std::to_string(3 + 2 * i + j), ids[j]);
    }
  }
}

TEST_F(SearchEngineTest, offsetEmptyIndexAndNoMatches) {
  CollectionHelper helper;
  for (bool populated : {false, true}) {
    if (populated) helper.index(flatdoc("id", "a", "body_w", "pear"), UpdateMessage::COMMIT);
    for (bool count : {false, true}) {
      auto req = localReq(helper.getSearchEngine());
      req->collection("main").topDocs("q").matchQuery("body_w", "apple")
          .offset(INT64_MAX).limit(5).countLimit(count ? -1 : 0);
      req->execute();
      ASSERT_OK(req);
      ASSERT_EQ(1u, req->responses.size());
      ASSERT_NE(nullptr, req->docList());
      EXPECT_EQ(INT64_MAX, req->docList()->offset);
      EXPECT_EQ(0, req->docList()->row_count);
      EXPECT_EQ(count ? std::optional<int64_t>(0) : std::nullopt, req->docList()->found);
      EXPECT_FALSE(req->docList()->more);
      EXPECT_FALSE(req->responses[0]->proto.more);
    }
  }
}

TEST_F(SearchEngineTest, offsetNegativeRejected) {
  CollectionHelper helper;
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().offset(-2);
  req->execute();
  EXPECT_FALSE(req->ok());
  EXPECT_NE(std::string::npos, req->errorMsg().find("top_docs 'q': offset must be >= 0"))
      << req->errorMsg();
}

TEST_F(SearchEngineTest, offsetCachedMembership) {
  CollectionHelper helper;
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  for (int i = 0; i < 20; i++) {
    helper.index(flatdoc("id", std::to_string(i), "body_w",
                        i < 12 ? "apple pear" : "apple other pear", "rank_i", (int64_t)i));
  }
  helper.commit();
  // A phrase's cached membership removes verification in both ranking paths.
  for (bool fieldSort : {false, true}) {
    for (int round = 0; round < 2; round++) {
      auto req = localReq(helper.getSearchEngine());
      auto& q = req->collection("main").topDocs("q").fields({"id"})
          .offset(3).limit(5).countLimit();
      q.rawQuery() = qb::constantScore(q.mr(), qb::phraseText(q.mr(), "body_w", "apple pear"));
      if (fieldSort) qb::sort(q, "rank_i", qb::DESC);
      SkipStatsGuard stats;
      req->execute(false);
      ASSERT_OK(req);
      EXPECT_EQ(12, req->docList()->found.value_or(-1));
      EXPECT_EQ(fieldSort ? (std::vector<std::string>{"8", "7", "6", "5", "4"})
                          : (std::vector<std::string>{"3", "4", "5", "6", "7"}),
                resultIds(*req, "q"));
      if (round == 1) {
        EXPECT_GT(fieldSort ? SkipStats::cacheFirstFieldSortWeightSkips
                            : SkipStats::cacheFirstConstantTopKWeightSkips, 0);
      }
    }
  }
}


TEST_F(SearchEngineTest, offsetCachedFieldSortPlannerDepth) {
  CollectionHelper helper;
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  std::vector<Doc> docs;
  std::vector<std::pair<int64_t, std::string>> members;
  for (int i = 0; i < 4096; i++) {
    int64_t rank = (int64_t)(((uint32_t)i * 2654435761u) % 100003);
    docs.push_back(flatdoc("id", std::to_string(i), "rank_i", rank,
                           "body_w", i % 2 == 0 ? "apple pear" : "other"));
    if (i % 2 == 0) members.push_back({rank, std::to_string(i)});
  }
  std::sort(members.begin(), members.end());
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  // Eight numeric leaf zones, uniform keys: depth 1 builds the membership,
  // whose predicted floor of two leaves the exact-domain driver serves in
  // bound order; at depth 50 the floor covers all eight and the driver walks
  // the domain, so its plan must use offset + limit even though limit stays
  // 1.
  BestFirstGuard bestFirst(false, false);
  for (int round = 0; round < 4; round++) {
    int32_t offset = round == 3 ? 49 : 0;
    auto req = localReq(helper.getSearchEngine());
    auto& q = req->collection("main").topDocs("q").fields({"id"})
        .limit(1).offset(offset).countLimit();
    q.rawQuery() = qb::boolean(q.mr(), {},
        {qb::match(q.mr(), "body_w", "apple"), qb::match(q.mr(), "body_w", "pear")});
    qb::sort(q, "rank_i", qb::ASC);
    SkipStatsGuard stats;
    req->execute(false);
    ASSERT_OK(req);
    EXPECT_EQ(2048, req->docList()->found.value_or(-1));
    EXPECT_EQ((std::vector<std::string>{members[(size_t)offset].second}),
              resultIds(*req, "q"));
    if (round > 1) {
      EXPECT_EQ(1, SkipStats::cacheFirstFieldSortWeightSkips);
      EXPECT_EQ(1, SkipStats::wholeFieldSortHits);
      EXPECT_EQ(1, SkipStats::wholeFieldSortBestFirstActivations);
      EXPECT_EQ(0, SkipStats::wholeFieldSortLadderFallbacks);
      EXPECT_EQ(round == 2 ? 1 : 0, SkipStats::fieldSortBestFirstActivations);
      EXPECT_EQ(round == 2 ? 0 : 1, SkipStats::fieldSortDocOrderSweeps
                                        + SkipStats::fieldSortDomainScans);
    }
  }
}

TEST_F(SearchEngineTest, forcedCountCompositionKeepsCanonicalScores) {
  SearchOverridesGuard defaultPlan(TopDocsReq::disableProvedDensityCompositionForTests);
  TopDocsReq::disableProvedDensityCompositionForTests = true;
  CollectionHelper helper("forced_count_composition");
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 1600; doc++) {
      std::string body = "pad";
      if (doc % 2) body += " alpha alpha";
      if (doc % 3) body += " beta";
      if (doc % 5) body += " gamma gamma gamma";
      if (doc % 7) body += " delta";
      if (doc % 11 == 0) body += " excluded";
      if (doc % 13 == 0) body += " alpha beta";
      docs.push_back(flatdoc("id", std::to_string(segment) + "_" + std::to_string(doc), "body_w", body));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("1_1", UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  reader->filterCache()->resize(0);
  WholeMembershipPlanGuard whole(true);
  SearchOverridesGuard guard(TopDocsReq::forceExactCountTopKCompositionForTests);
  struct Result {
    int64_t count;
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    int64_t forced;
    int64_t rejected;
    int64_t compositions;
    int64_t profitabilityRejects;
  };
  auto run = [&](auto makeQuery, bool forced, bool prepared = false) {
    TopDocsReq::forceExactCountTopKCompositionForTests = forced;
    auto req = localReq(helper.getSearchEngine());
    req->testForcePrepare = prepared;
    auto& top = req->topDocs("q").countLimit().getScores().fields({"id"}).limit(10);
    top.rawQuery() = makeQuery(req->mr);
    SkipStatsGuard stats;
    req->execute(reader, false);
    EXPECT_OK(req);
    return Result{req->getMatchCount("q"), resultIds(*req, "q"), resultScoreMap(*req, "q"),
        SkipStats::forcedExactCountTopKCompositions,
        SkipStats::forcedExactCountTopKCertificateRejects + SkipStats::forcedExactCountTopKCapabilityRejects,
        SkipStats::exactCountTopKCompositions, SkipStats::exactCountTopKProfitabilityRejects};
  };
  auto check = [&](auto makeQuery, bool accepted = true, bool prepared = false) {
    auto off = run(makeQuery, false, prepared);
    auto on = run(makeQuery, true, prepared);
    EXPECT_EQ(0, off.forced);
    EXPECT_EQ(off.count, on.count);
    EXPECT_EQ(off.ids, on.ids);
    expectBitIdenticalScoreMap(off.scores, on.scores);
    if (accepted) { EXPECT_GT(on.forced, 0); }
    else { EXPECT_EQ(0, on.forced); EXPECT_GT(on.rejected, 0); }
  };
  for (int clauses : {2, 3, 4}) for (bool filtered : {false, true}) {
    SCOPED_TRACE(clauses);
    SCOPED_TRACE(filtered);
    check([&](auto& mr) {
      std::array<std::string_view, 4> terms{"alpha", "beta", "gamma", "delta"};
      std::vector<api::Query> required;
      for (int i = 0; i < clauses; i++) required.push_back(
          qb::boost(mr, qb::match(mr, "body_w", terms[(size_t)i]), 1.3f + (float)i * 0.7f));
      std::vector<api::Query> filters;
      if (filtered) filters.push_back(qb::match(mr, "body_w", "excluded"));
      return qb::boolean(mr, required, {}, {}, filters);
    });
  }
  check([](auto& mr) {
    return qb::boolean(mr, {qb::match(mr, "body_w", "alpha"), qb::match(mr, "body_w", "beta")},
        {}, {qb::match(mr, "body_w", "excluded")});
  });
  for (int minMatch : {0, 1}) {
    SCOPED_TRACE(minMatch);
    check([&](auto& mr) {
      return qb::boolean(mr, {qb::match(mr, "body_w", "alpha"), qb::match(mr, "body_w", "beta")},
          {qb::match(mr, "body_w", "gamma"), qb::match(mr, "body_w", "delta")}, {}, {}, minMatch);
    });
  }
  check([](auto& mr) {
    return qb::boolean(mr, {qb::boolean(mr,
        {qb::match(mr, "body_w", "alpha"), qb::match(mr, "body_w", "beta")}),
        qb::match(mr, "body_w", "gamma")});
  });
  check([](auto& mr) {
    return qb::boolean(mr, {qb::phraseWords(mr, "body_w", {"alpha", "beta"}),
        qb::match(mr, "body_w", "gamma")});
  });
  check([](auto& mr) {
    auto query = qb::phraseWords(mr, "body_w", {"alpha", "beta"});
    std::get<api::PhraseQuery>(query.kind).slop = 2;
    return query;
  }, false);
  check([](auto& mr) {
    return qb::boolean(mr, {qb::match(mr, "body_w", "alpha"), qb::match(mr, "body_w", "beta")});
  }, false, true);

  {
    SearchOverridesGuard screen(TopDocsReq::exactCountTopKMinCandidateDensityInverseForTests);
    for (int inverse : {0, 128}) for (bool phrase : {false, true}) {
      TopDocsReq::exactCountTopKMinCandidateDensityInverseForTests = inverse;
      auto make = [&](auto& mr) {
        return phrase ? qb::phraseWords(mr, "body_w", {"alpha", "beta"})
            : qb::match(mr, "body_w", "alpha beta gamma");
      };
      auto off = run(make, false), on = run(make, true);
      EXPECT_EQ(0, on.forced + on.rejected);
      EXPECT_EQ(off.compositions, on.compositions);
      EXPECT_EQ(off.profitabilityRejects, on.profitabilityRejects);
      EXPECT_EQ(off.count, on.count);
      EXPECT_EQ(off.ids, on.ids);
      expectBitIdenticalScoreMap(off.scores, on.scores);
    }
  }

  TopDocsReq::forceExactCountTopKCompositionForTests = true;
  {
    auto nested = localReq(helper.getSearchEngine());
    auto& outer = nested->topDocs("outer").matchQuery("id", "0_1").countLimit().limit(0);
    outer.topDocs("inner").exprQuery("body_w:(+alpha +beta)")
        .countLimit().getScores().fields({"id"}).limit(10);
    SkipStatsGuard stats;
    nested->execute(reader, false);
    EXPECT_OK(nested);
    EXPECT_EQ(0, SkipStats::forcedExactCountTopKCompositions);
    EXPECT_GT(SkipStats::forcedExactCountTopKCapabilityRejects, 0);
  }

  TopDocsReq::forceExactCountTopKCompositionForTests = false;
  auto req = localReq(helper.getSearchEngine());
  req->reader = reader;
  req->schema = helper.collection().getSchema();
  req->topDocs("q").exprQuery("body_w:(+alpha +beta)").countLimit().getScores().limit(10);
  auto* root = ProtobufSearchParser(*req).parse();
  ReadFrameBinding reqReads(ReadFrame::independent(&req->readScope));
  req->materialize();
  auto* top = dynamic_cast<TopDocsReq*>(root->subOps.at("q"));
  ASSERT_NE(nullptr, top);
  EXPECT_EQ(nullptr, top->countWeight);
  EXPECT_EQ(nullptr, top->rankingWeight);
  EXPECT_FALSE(top->forcedExactCountTopKComposition);
}

TEST_F(SearchEngineTest, forcedCompositionYieldsToWholeMembershipOutcomes) {
  CollectionHelper helper("forced_whole_precedence");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{
      .maxBytes = 1024 * 1024, .maxEntryBytes = 1024 * 1024, .minSegmentDocs = 0, .admissionThreshold = 2, .maxMetadataBytes = 64 * 1024});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 1000; doc++) docs.push_back(flatdoc(
      "id", std::to_string(doc), "body_w", doc % 2 ? "facta factb" : "facta"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  WholeMembershipPlanGuard whole(false);
  SearchOverridesGuard force(TopDocsReq::forceExactCountTopKCompositionForTests);
  TopDocsReq::forceExactCountTopKCompositionForTests = true;
  auto run = [&]() {
    return runWholeTopK(helper.getSearchEngine(), "forced_whole_precedence",
        WholeTopKFamily::INTERSECTION, "fact", 10);
  };
  auto first = run();
  EXPECT_EQ(1, first.bypasses);
  EXPECT_GT(first.compositions, 0);
  auto learned = run();
  EXPECT_EQ(0, learned.builds + learned.compositions);
  EXPECT_EQ(1, learned.localCounts);
  expectSameWholeTopK(first, learned);
  EXPECT_EQ(0u, cache->counters().residentBytes);
  auto wire = localReq(helper.getSearchEngine());
  seedWholeMembership(helper, wholeTopKQuery(wire->mr, WholeTopKFamily::INTERSECTION, "fact", false));
  EXPECT_EQ(1, run().cardinalityCounts);
  cache->resize(1);
  ASSERT_EQ(0u, cache->counters().residentBytes);
  auto remembered = run();
  EXPECT_EQ(0, remembered.bypasses);
  EXPECT_EQ(0, remembered.hits);
  EXPECT_EQ(0, remembered.builds);
  EXPECT_EQ(1, remembered.cardinalityCounts);
  EXPECT_EQ(0, remembered.compositions);
  cache->resize(1024 * 1024);
  {
    SearchOverridesGuard facts(QueryPrep::disableCanonicalCountFactsForTests);
    QueryPrep::disableCanonicalCountFactsForTests = true;
    EXPECT_EQ(1, run().bypasses);
    EXPECT_EQ(1, run().builds);
  }
  auto hit = run();
  EXPECT_EQ(0, hit.hits);
  EXPECT_EQ(1, hit.cardinalityCounts);
  EXPECT_EQ(0, hit.compositions);
  expectSameWholeTopK(first, hit);
  ASSERT_TRUE(helper.deleteById("1", UpdateMessage::COMMIT).success);
  cache->resize(1);
  auto local = run();
  EXPECT_EQ(499, local.found);
  EXPECT_EQ(1, local.localCounts);
  EXPECT_EQ(0, local.compositions);

}

TEST_F(SearchEngineTest, provedDensitySelectsSegmentsBeforeConstructingCompanions) {
  CollectionHelper helper("proved_density");
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 64; doc++) {
      std::string body = "pad";
      if (doc < 48 - segment) body += " wide";
      if (doc < 40) body += " excluded";
      if (doc < 32) body += " a";
      if (doc >= 24 + segment) body += " b";
      if (doc % 2) body += " c";
      if (doc % 5 == 0) body += " helen";
      if (doc % 7 == 0) body += " ambassador";
      if (doc % 3 == 0) body += " troy";
      if (doc % 4 == 0) body += " italy";
      docs.push_back(flatdoc("id", std::to_string(segment) + "_" + std::to_string(doc), "body_w", body));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  reader->filterCache()->resize(0);
  WholeMembershipPlanGuard whole(true);
  SearchOverridesGuard switches(TopDocsReq::disableProvedDensityCompositionForTests,
      TopDocsReq::forceExactCountTopKCompositionForTests, TopDocsReq::provedDensityCompositionInverseForTests);
  TopDocsReq::provedDensityCompositionInverseForTests = 8;
  TopDocsReq::forceExactCountTopKCompositionForTests = false;
  auto make = [&](std::string_view query, bool filtered = false) {
    auto req = localReq(helper.getSearchEngine());
    req->schema = reader->schema(); req->reader = reader;
    auto& top = req->topDocs("q").exprQuery(std::string("body_w:(") + std::string(query) + ")")
        .countLimit().getScores().fields({"id"}).limit(10);
    if (filtered) top.matchFilter("body_w", "c");
    return req;
  };
  auto inspect = [&](std::string_view query, bool companions) {
    auto req = make(query);
    auto* root = ProtobufSearchParser(*req).parse();
    ReadFrameBinding reqReads(ReadFrame::independent(&req->readScope));
    req->materialize();
    auto* op = dynamic_cast<TopDocsReq*>(root->subOps.at("q"));
    EXPECT_EQ(companions, op->countWeight != nullptr);
    EXPECT_EQ(companions, op->rankingWeight != nullptr);
    if (companions && !op->forcedExactCountTopKComposition) {
      EXPECT_EQ(1, op->provedDensitySegments[0]);
      EXPECT_EQ(0, op->provedDensitySegments[1]);
    }
  };
  auto run = [&](std::string_view query, bool disabled, int proved, int forced, int suppliers) {
    TopDocsReq::disableProvedDensityCompositionForTests = disabled;
    auto req = make(query);
    SkipStatsGuard stats;
    req->execute(reader, false); EXPECT_OK(req);
    EXPECT_EQ(proved, SkipStats::provedDensityCompositions);
    EXPECT_EQ(forced, SkipStats::forcedExactCountTopKCompositions);
    EXPECT_EQ(suppliers, SkipStats::exactCountTopKCountSuppliers);
    return std::tuple{req->getMatchCount("q"), resultIds(*req, "q"), resultScoreMap(*req, "q")};
  };
  for (auto query : {"+wide -excluded", "+a +b c^2.3"}) {
    SCOPED_TRACE(query);
    TopDocsReq::disableProvedDensityCompositionForTests = false;
    inspect(query, true);
    auto base = run(query, true, 0, 0, 0);
    auto selected = run(query, false, 1, 0, 1);
    EXPECT_EQ(std::get<0>(base), std::get<0>(selected));
    EXPECT_EQ(std::get<1>(base), std::get<1>(selected));
    expectBitIdenticalScoreMap(std::get<2>(base), std::get<2>(selected));
    TopDocsReq::forceExactCountTopKCompositionForTests = true;
    auto forced = run(query, true, 0, 2, 2);
    expectBitIdenticalScoreMap(std::get<2>(base), std::get<2>(forced));
    EXPECT_EQ(std::get<1>(base), std::get<1>(forced));
    EXPECT_EQ(std::get<0>(base), std::get<0>(forced));
    TopDocsReq::forceExactCountTopKCompositionForTests = false;
    inspect(query, false);
    TopDocsReq::disableProvedDensityCompositionForTests = false;
    TopDocsReq::provedDensityCompositionInverseForTests = 1;
    inspect(query, false);
    TopDocsReq::provedDensityCompositionInverseForTests = 8;
  }
  for (auto query : {"+(helen wide) troy", "+(ambassador wide) italy"}) {
    SCOPED_TRACE(query);
    inspect(query, false);
    run(query, false, 0, 0, 0);
    TopDocsReq::forceExactCountTopKCompositionForTests = true;
    run(query, true, 0, 0, 0);
    TopDocsReq::forceExactCountTopKCompositionForTests = false;
    TopDocsReq::disableProvedDensityCompositionForTests = false;
  }
  {
    SearchOverridesGuard fold(disableTopDocsFilterFold);
    disableTopDocsFilterFold = true;
    auto req = make("+wide -excluded", true);
    auto* root = ProtobufSearchParser(*req).parse();
    ReadFrameBinding reqReads(ReadFrame::independent(&req->readScope));
    req->materialize();
    auto* op = dynamic_cast<TopDocsReq*>(root->subOps.at("q"));
    EXPECT_EQ(nullptr, op->countWeight);
    EXPECT_EQ(nullptr, op->rankingWeight);
    EXPECT_TRUE(op->provedDensitySegments.empty());
  }
  auto refused = make("+wide \"wide excluded\"~2");
  SkipStatsGuard stats;
  refused->execute(reader, false); EXPECT_OK(refused);
  EXPECT_EQ(2, SkipStats::provedDensityCompositionCertificateRejects);
  EXPECT_EQ(0, SkipStats::exactCountTopKCountSuppliers);
}

TEST_F(SearchEngineTest, scalarCountsLeaveFieldSortToFundMembershipAndKeepEvictedCounts) {
  for (bool topKFirst : {false, true}) {
    SCOPED_TRACE(topKFirst);
    std::string collection = topKFirst ? "topk_count_sort_fact" : "count_sort_fact";
    CollectionHelper helper(collection);
    auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .maxMetadataBytes = 64 * 1024});
    helper.getIndexWriter()->snapshots.readers.filterCache = cache;
    std::vector<Doc> docs;
    for (int doc = 0; doc < 128; doc++) {
      docs.push_back(flatdoc("id", std::to_string(doc), "sort_i", (int64_t)(127 - doc),
          "body_w", doc % 2 ? "other" : "countsorta countsortb"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto count = [&] {
      return runWholeCount(helper.getSearchEngine(), collection, [](auto& mr) {
        return qb::boolean(mr, {qb::match(mr, "body_w", "countsorta"),
                               qb::match(mr, "body_w", "countsortb")});
      });
    };
    WholeFieldSortRun off;
    {
      WholeMembershipPlanGuard disable(true);
      off = runWholeFieldSort(helper.getSearchEngine(), collection,
          "countsort", "sort_i", qb::ASC);
    }
    EXPECT_EQ(1, count().bypasses);
    if (topKFirst) {
      auto built = runWholeTopK(helper.getSearchEngine(), collection,
          WholeTopKFamily::INTERSECTION, "countsort", 10);
      EXPECT_EQ(0, built.builds);
      EXPECT_EQ(1, built.localCounts);
    } else {
      EXPECT_EQ(0, count().builds);
    }
    EXPECT_EQ(0u, cache->counters().buildAttempts);
    auto resident = count();
    EXPECT_EQ(64, resident.found);
    EXPECT_EQ(0, resident.hits);
    EXPECT_EQ(1, resident.cardinalityCounts);
    EXPECT_EQ(1, resident.weightSkips);
    EXPECT_EQ(1, resident.contextsOmitted);
    auto absent = runWholeFieldSort(helper.getSearchEngine(), collection,
        "countsort", "sort_i", qb::ASC);
    expectSameWholeFieldSort(off, absent);
    EXPECT_EQ(1, absent.bypasses);
    EXPECT_EQ(0, absent.builds);
    auto build = runWholeFieldSort(helper.getSearchEngine(), collection,
        "countsort", "sort_i", qb::ASC);
    expectSameWholeFieldSort(off, build);
    EXPECT_EQ(1, build.builds);
    auto sorted = runWholeFieldSort(helper.getSearchEngine(), collection,
        "countsort", "sort_i", qb::ASC);
    expectSameWholeFieldSort(off, sorted);
    EXPECT_EQ(1, sorted.hits);
    EXPECT_EQ(1, sorted.weightSkips);
    EXPECT_EQ(0, sorted.builds);
    evictFilterValues(*cache);
    auto before = cache->counters();
    auto remembered = count();
    EXPECT_EQ(64, remembered.found);
    EXPECT_EQ(1, remembered.cardinalityCounts);
    EXPECT_EQ(0, remembered.fallbackSuppliers + remembered.builds + remembered.hits);
    auto after = cache->counters();
    EXPECT_EQ(before.buildAttempts, after.buildAttempts);
    EXPECT_EQ(before.assumedCharges, after.assumedCharges);
    EXPECT_EQ(before.assumedCredits, after.assumedCredits);
    EXPECT_EQ(before.hits, after.hits);
  }
}

TEST_F(SearchEngineTest, countFactsPreflightNeedsEveryDeleteFreeSegment) {
  CollectionHelper helper("count_preflight");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  auto add = [&](int segment) {
    std::vector<Doc> docs;
    for (int i = 0; i < 32; i++) {
      docs.push_back(flatdoc("id", std::to_string(segment) + "_" + std::to_string(i),
          "body_w", i % 6 == 0 ? "alpha beta" : i % 2 == 0 ? "alpha" : "beta"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  };
  auto run = [&] {
    return runWholeCount(helper.getSearchEngine(), "count_preflight", [](auto& mr) {
      return qb::boolean(mr, {qb::match(mr, "body_w", "alpha"), qb::match(mr, "body_w", "beta")});
    });
  };
  add(0);
  run(); run();
  auto known = run();
  EXPECT_EQ(6, known.found);
  EXPECT_EQ(1, known.weightSkips);
  EXPECT_EQ(1, known.contextsOmitted);
  EXPECT_EQ(0, known.hits + known.builds + known.fallbackSuppliers);
  add(1);
  auto partial = run();
  EXPECT_EQ(12, partial.found);
  EXPECT_EQ(0, partial.weightSkips);
  EXPECT_EQ(1, partial.fallbackSuppliers);
  EXPECT_EQ(1, run().weightSkips);
  EXPECT_EQ(0u, cache->counters().buildAttempts);
  ASSERT_TRUE(helper.deleteById("1_0", UpdateMessage::COMMIT).success);
  auto deleted = run();
  EXPECT_EQ(11, deleted.found);
  EXPECT_EQ(0, deleted.weightSkips);
  EXPECT_EQ(1, deleted.builds);
}

TEST_F(SearchEngineTest, boundedNumberConsumersNeverFinanceWholeMembership) {
  CollectionHelper helper("bounded_scalar");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int i = 0; i < 96; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "body_w",
        i % 6 == 0 ? "bounda boundb boundb" : i % 2 == 0 ? "bounda" : "boundb"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto run = [&](int limit, bool nested = false, bool constant = false) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("bounded_scalar");
    auto& top = nested ? req->topDocs("outer").allQuery().limit(0).topDocs("q") : req->topDocs("q");
    top.countLimit(constant ? -1 : 8).limit(limit).fields({"id"}).getScores();
    top.rawQuery() = wholeTopKQuery(req->mr, WholeTopKFamily::INTERSECTION, "bound", constant);
    SkipStatsGuard stats;
    req->execute(false); EXPECT_OK(req);
    EXPECT_EQ(0, SkipStats::canonicalCountFactsRecorded);
    const auto* result = nested ? (*req->docList("outer")->ops.find("q"))->docList() : req->docList("q");
    std::vector<std::pair<std::string, uint32_t>> ranked;
    if (limit) {
      const auto& ids = std::get<api::ColStr>(result->columns.at("id").kind).v;
      const auto& scores = std::get<api::ColFloat>(result->columns.at("_score_").kind).v;
      for (size_t i = 0; i < ids.size(); i++) ranked.emplace_back(ids[i], std::bit_cast<uint32_t>(scores[i]));
    }
    return std::pair{*result->found, ranked};
  };
  decltype(run(0)) countOff;
  decltype(run(10)) rankedOff, nestedOff;
  {
    WholeMembershipPlanGuard disabled(true);
    countOff = run(0);
    rankedOff = run(10);
    nestedOff = run(10, true);
  }
  for (int i = 0; i < 3; i++) {
    EXPECT_EQ(countOff, run(0));
    EXPECT_EQ(rankedOff, run(10));
    EXPECT_EQ(nestedOff, run(10, true));
  }
  EXPECT_EQ(0u, cache->counters().buildAttempts);
  for (const auto& row : cache->dump(100, nullptr, true)) for (const auto& value : row.values) {
    EXPECT_EQ(-1, value.rawCardinality);
    EXPECT_EQ(0, value.owed);
  }
  auto wire = localReq(helper.getSearchEngine());
  seedWholeMembership(helper, wholeTopKQuery(wire->mr, WholeTopKFamily::INTERSECTION, "bound", false));
  auto before = cache->counters();
  auto seeded = run(10);
  auto seededNested = run(10, true);
  EXPECT_EQ(rankedOff.second, seeded.second);
  EXPECT_EQ(nestedOff.second, seededNested.second);
  EXPECT_EQ(16, seeded.first);
  EXPECT_EQ(16, seededNested.first);
  EXPECT_EQ(before.buildAttempts, cache->counters().buildAttempts);
  EXPECT_EQ(before.hits, cache->counters().hits);
  EXPECT_EQ(before.assumedCharges, cache->counters().assumedCharges);
  EXPECT_EQ(before.assumedCredits, cache->counters().assumedCredits);
  run(10, false, true);
  EXPECT_EQ(before.assumedCredits + 1, cache->counters().assumedCredits);
}

TEST_F(SearchEngineTest, scalarPreflightCreditsOnlySegmentsThatNeedMembership) {
  CollectionHelper helper("scalar_hit_credit");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  for (int seg = 0; seg < 3; seg++) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 96; doc++) {
      std::string body = "pad";
      if (doc % 2 == 0) body += " alpha";
      if (doc % 3 == 0) body += " beta";
      docs.push_back(flatdoc("id", std::to_string(seg) + "_" + std::to_string(doc), "body_w", body));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("2_0", UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(3u, reader->segments().size());
  auto run = [&](int limit, int64_t countLimit = -1) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("scalar_hit_credit").topDocs("q")
        .exprQuery("body_w:(+alpha +beta)").countLimit(countLimit).limit(limit);
    if (limit) top.getScores().fields({"id"});
    req->execute(false); EXPECT_OK(req);
    if (countLimit < 0) {
      EXPECT_EQ(47, req->getMatchCount("q"));
    }
    return std::pair{resultIds(*req, "q"), resultScoreMap(*req, "q")};
  };
  std::pair<std::vector<std::string>, std::map<std::string, float>> off;
  {
    WholeMembershipPlanGuard disabled(true);
    off = run(10);
  }
  run(0); run(0);
  auto wire = localReq(helper.getSearchEngine());
  seedWholeMembership(helper, qb::boolean(wire->mr,
      {qb::match(wire->mr, "body_w", "alpha"), qb::match(wire->mr, "body_w", "beta")}));
  ASSERT_EQ(3u, cache->counters().builds);
  uint64_t deletedPrice = 0;
  for (const auto& entry : cache->dump(100, nullptr)) for (const auto& value : entry.values) {
    for (const auto& segment : reader->segments()) {
      if (segment.segInfo.seg_id == value.segId && segment.hasDeletes()) {
        deletedPrice = (uint64_t)value.productionNanos;
      }
    }
  }
  for (int limit : {0, 10}) {
    SkipStatsGuard stats;
    auto before = cache->counters();
    auto result = run(limit);
    if (limit) {
      EXPECT_EQ(off.first, result.first);
      expectBitIdenticalScoreMap(off.second, result.second);
    } else {
      EXPECT_EQ(0, SkipStats::cacheFirstMembershipWeightSkips);
    }
    EXPECT_EQ(before.hits + 1, cache->counters().hits);
    EXPECT_EQ(before.assumedCredits + 1, cache->counters().assumedCredits);
    EXPECT_EQ(before.observedCredits, cache->counters().observedCredits);
    EXPECT_EQ(before.estimatedSavedNanos + deletedPrice, cache->counters().estimatedSavedNanos);
  }
  auto before = cache->counters();
  auto ranked = run(10, 0);
  EXPECT_EQ(off.first, ranked.first);
  expectBitIdenticalScoreMap(off.second, ranked.second);
  EXPECT_EQ(before.hits, cache->counters().hits);
  EXPECT_EQ(before.assumedCredits, cache->counters().assumedCredits);
  auto bounded = run(10, 5);
  EXPECT_EQ(off.first, bounded.first);
  expectBitIdenticalScoreMap(off.second, bounded.second);
  // A mixed reader retains weights; a bounded root keeps its ordinary route.
  EXPECT_EQ(before.assumedCredits, cache->counters().assumedCredits);
}

TEST_F(SearchEngineTest, trackedCountFirstLearnsWithoutMembership) {
  CollectionHelper helper("scalar_counts");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int doc = 0; doc < 96; doc++) {
    std::string body = "pad";
    if (doc % 2 == 0) body += " alpha";
    if (doc % 3 == 0) body += " beta";
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", body));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  SearchOverridesGuard switches(QueryPrep::disableCanonicalCountFactsForTests);
  auto run = [&](int limit, bool facts, int recorded, int read, int counted = 0) {
    QueryPrep::disableCanonicalCountFactsForTests = !facts;
    auto req = localReq(helper.getSearchEngine());
    req->collection("scalar_counts");
    req->topDocs("q").exprQuery("body_w:(+alpha +beta)").countLimit().getScores()
        .fields({"id"}).limit(limit);
    SkipStatsGuard stats;
    req->execute(false); EXPECT_OK(req);
    EXPECT_EQ(16, req->getMatchCount("q"));
    EXPECT_EQ(recorded, SkipStats::canonicalCountFactsRecorded);
    EXPECT_EQ(read, SkipStats::canonicalCountFactsRead);
    EXPECT_EQ(counted, SkipStats::wholeTopKCountLocalCounts);
    if (read) {
      EXPECT_EQ(0, SkipStats::wholeCountFallbackSuppliers + SkipStats::wholeTopKCountFallbackSuppliers);
      EXPECT_EQ(0, SkipStats::wholeCountHits + SkipStats::wholeTopKCountHits);
    }
    return std::pair{resultIds(*req, "q"), resultScoreMap(*req, "q")};
  };
  for (int64_t countLimit : {0, 8}) {
    auto req = localReq(helper.getSearchEngine()); req->collection("scalar_counts");
    req->topDocs("q").exprQuery("body_w:(+alpha +beta)")
        .countLimit(countLimit).getScores().limit(10);
    SkipStatsGuard stats;
    req->execute(false); EXPECT_OK(req);
    EXPECT_EQ(0, SkipStats::canonicalCountFactsRecorded + SkipStats::canonicalCountFactsRead);
  }
  auto first = run(10, true, 0, 0);
  // The tracked request counts apart from ranking and keeps no set.
  auto counted = run(10, true, 1, 0, 1);
  EXPECT_EQ(first.first, counted.first);
  expectBitIdenticalScoreMap(first.second, counted.second);
  auto known = run(10, true, 0, 1);
  EXPECT_EQ(first.first, known.first);
  expectBitIdenticalScoreMap(first.second, known.second);
  run(0, true, 0, 1);
  EXPECT_EQ(0u, cache->counters().buildAttempts);
  EXPECT_EQ(0u, cache->counters().assumedCharges);
  EXPECT_EQ(0u, cache->counters().assumedCredits);
  EXPECT_EQ(0u, cache->bytesUsed());
  // A membership demand for the same key still buys its set.
  QueryPrep::disableCanonicalCountFactsForTests = true;
  run(10, false, 0, 0);
  EXPECT_EQ(1u, cache->counters().buildAttempts);
  auto before = cache->counters();
  auto resident = run(10, true, 0, 1);
  expectBitIdenticalScoreMap(first.second, resident.second);
  auto after = cache->counters();
  EXPECT_EQ(before.buildAttempts, after.buildAttempts);
  EXPECT_EQ(before.hits, after.hits);
  EXPECT_EQ(before.assumedCredits, after.assumedCredits);
}

TEST_F(SearchEngineTest, countStagesRecordFactsPerCanonicalSegment) {
  CollectionHelper helper("composed_scalar_facts");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  for (int seg = 0; seg < 3; seg++) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 96; doc++) {
      std::string body = "pad";
      if (doc % 2 == 0) body += " alpha";
      if (doc % 3 == 0) body += " beta";
      docs.push_back(flatdoc("id", std::to_string(seg) + "_" + std::to_string(doc), "body_w", body));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("2_0", UpdateMessage::COMMIT).success);
  SearchOverridesGuard forced(TopDocsReq::forceExactCountTopKCompositionForTests);
  TopDocsReq::forceExactCountTopKCompositionForTests = true;
  auto run = [&](int records, int reads, int compositions) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("composed_scalar_facts");
    req->topDocs("q").exprQuery("body_w:(+alpha +beta)").countLimit().getScores().fields({"id"}).limit(10);
    SkipStatsGuard stats;
    req->execute(false); EXPECT_OK(req);
    EXPECT_EQ(47, req->getMatchCount("q"));
    EXPECT_EQ(records, SkipStats::canonicalCountFactsRecorded);
    EXPECT_EQ(reads, SkipStats::canonicalCountFactsRead);
    EXPECT_EQ(compositions, SkipStats::forcedExactCountTopKCompositions);
    return std::pair{resultIds(*req, "q"), resultScoreMap(*req, "q")};
  };
  cache->resize(0);
  auto off = run(0, 0, 3);
  cache->resize(1024 * 1024);
  auto first = run(2, 0, 0);
  auto known = run(0, 2, 0);
  EXPECT_EQ(off.first, first.first);
  EXPECT_EQ(off.first, known.first);
  expectBitIdenticalScoreMap(off.second, first.second);
  expectBitIdenticalScoreMap(off.second, known.second);
  EXPECT_EQ(1u, cache->counters().buildAttempts);
  EXPECT_EQ(1u, cache->counters().builds);
}

TEST_F(SearchEngineTest, scalarFactsKeepTheExistingKnownCountRankingFormation) {
  CollectionHelper helper("scalar_rank_formation");
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.maxEntryBytes = 1024 * 1024, .minSegmentDocs = 0, .maxMetadataBytes = 64 * 1024});
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  std::vector<Doc> docs;
  for (int doc = 0; doc < 96; doc++) {
    std::string body = "pad";
    if (doc % 2 == 0) body += " alpha";
    if (doc % 3 == 0) body += " beta beta";
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", body));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  SearchOverridesGuard switches(QueryPrep::disableCanonicalCountFactsForTests,
      TopDocsReq::forceExactCountTopKCompositionForTests);
  TopDocsReq::forceExactCountTopKCompositionForTests = true;
  auto run = [&](bool facts, int refused, int reads) {
    QueryPrep::disableCanonicalCountFactsForTests = !facts;
    auto req = localReq(helper.getSearchEngine()); req->collection("scalar_rank_formation");
    req->topDocs("q").exprQuery("body_w:(+(alpha beta) pad)")
        .countLimit().getScores().fields({"id"}).limit(10);
    SkipStatsGuard stats;
    req->execute(false); EXPECT_OK(req);
    EXPECT_EQ(64, req->getMatchCount("q"));
    EXPECT_EQ(refused, SkipStats::forcedExactCountTopKCertificateRejects);
    EXPECT_EQ(reads, SkipStats::canonicalCountFactsRead);
    return std::pair{resultIds(*req, "q"), resultScoreMap(*req, "q")};
  };
  run(false, 1, 0);
  run(false, 0, 0);
  EXPECT_EQ(1u, cache->counters().builds);
  cache->resize(1);
  auto oldKnown = run(false, 0, 0);
  auto fact = run(true, 0, 1);
  EXPECT_EQ(oldKnown.first, fact.first);
  expectBitIdenticalScoreMap(oldKnown.second, fact.second);
  EXPECT_EQ(1u, cache->counters().builds);
}

// max_parallel picks where work runs, never what it returns: adaptive (0,
// with a 1 ns grain so it publishes) and every sibling (-1) must render the
// same response as serial inline (-2). (1 differs from -2 only in which thread
// runs the request.) Each row states whether 0 can publish, so a row cannot
// pass on another row's or another mode's spawns.
TEST_F(SearchEngineTest, maxParallelNeverChangesResults) {
  CollectionHelper helper("max_parallel");
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  auto& vector = schema.field("v_v");
  vector.type = api::FieldDef::FieldClass::VECTOR;
  vector.column = true;
  vector.dims = 2;
  vector.metric = api::VectorMetric::L2;
  schema.set(helper.collection());
  const char* words[] = {"alpha", "alpha beta", "beta gamma", "alpha gamma beta", "gamma"};
  for (int seg = 0; seg < 5; seg++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 80; i++) {
      int64_t n = seg * 80 + i;
      docs.push_back(flatdoc("id", std::to_string(n), "body_w", words[(n * 7) % 5],
          "cat_s", "c" + std::to_string(n % 6), "key_s", "k" + std::to_string(n % 13), "n_i", n,
          "v_v", std::vector<float>{(float)(n % 17), (float)(n % 11)}));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ(5u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  struct Run { std::string rendered; int64_t spawns; };
  auto run = [&](std::string_view body, int32_t maxParallel, size_t docs) {
    TaskSpawnCounter spawns;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(body, req->rawRequest(), req->mr);
    req->collection("max_parallel").execute(maxParallel);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1u, req->responses.size());
    if (!req->ok() || req->responses.size() != 1) return Run{"", spawns.count()};
    EXPECT_EQ(docs, req->getDocs().size());
    glz::generic_sorted_u64 json;
    EXPECT_FALSE(glz::read_json(json, renderSearchResponseBody(req->responses[0]->proto)));
    return Run{glz::write_json(json).value(), spawns.count()};
  };
  struct Case { std::string_view body; bool adaptive; size_t docs; std::vector<std::string_view> shows; };
  // count_limit 0 keeps score-ranked lists on the shared-bound (PRUNED) path,
  // independent of the filter cache. An exact count fans out too when scores
  // rank the list; field sorts, collapse and diversify stay serial under 0.
  // kNN scan units fan out.
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  for (const Case& c : std::initializer_list<Case>{
      {R"j({"query":"body_w:alpha","get_scores":true,"count_limit":0,"fields":["id"],"limit":15})j", true, 15, {"_score_"}},
      {R"j({"query":"body_w:alpha body_w:gamma","get_scores":true,"count_limit":0,"fields":["id"],"limit":15})j", true, 15, {"_score_"}},
      {R"j({"query":"body_w:alpha AND body_w:beta","get_scores":true,"count_limit":0,"fields":["id"],"limit":15})j", true, 15, {"_score_"}},
      {R"j({"query":"body_w:\"alpha beta\"","get_scores":true,"count_limit":0,"fields":["id"],"limit":15})j", true, 15, {"_score_"}},
      {R"j({"query":"body_w:beta","limit":0,"count_limit":-1,"ops":{
          "cats":{"field_facet":{"field":"cat_s","limit":-1}},
          "ranges":{"range_facet":{"field":"n_i","start":0,"end":400,"gap":50}},
          "total":{"expr_op":"sum(n_i)"}}})j", true, 0, {"\"found\":240",
          "\"cats\":{\"buckets\":[{\"count\":41,\"val\":\"c3\"}",
          "\"ranges\":{\"buckets\":[{\"count\":30,\"val\":[0,50]}", "\"total\":48040"}},
      {R"j({"query":"body_w:alpha","get_scores":true,"count_limit":-1,"fields":["id"],"limit":15})j", true, 15, {"\"found\":240"}},
      {R"j({"query":"body_w:\"alpha beta\"","get_scores":true,"count_limit":-1,"fields":["id"],"limit":15})j", true, 15, {"\"found\":80"}},
      {R"j({"query":"body_w:alpha body_w:gamma","get_scores":true,"count_limit":-1,"fields":["id"],"limit":15})j", true, 15, {"\"found\":400"}},
      {R"j({"query":"body_w:beta AND NOT body_w:gamma","get_scores":true,"count_limit":-1,"fields":["id"],"limit":15})j", true, 15, {"\"found\":80"}},
      {R"j({"query":"n_i:[30 TO 350]","get_scores":true,"count_limit":-1,"fields":["id"],"limit":15})j", true, 15, {"\"found\":321"}},
      {R"j({"query":"n_i:[30 TO 350]","sort":"n_i desc","count_limit":-1,"fields":["id","n_i"],"limit":15})j", false, 15, {"\"found\":321"}},
      {R"j({"query":"body_w:gamma","collapse":"key_s","sort":"n_i asc","count_limit":-1,"fields":["id"],"limit":8})j", false, 8, {"\"found\":"}},
      {R"j({"query":"body_w:alpha body_w:gamma","diversify":{"field":"key_s","max_per_key":1},"get_scores":true,"count_limit":-1,"fields":["id"],"limit":8})j", false, 8, {"\"found\":13,\"found_groups\":13"}},
      {R"j({"query":"body_w:\"alpha beta\"","diversify":{"field":"key_s","max_per_key":1},"get_scores":true,"count_limit":-1,"fields":["id"],"limit":8})j", false, 8, {"\"found\":13,\"found_groups\":13"}},
      {R"j({"query":{"knn":{"field":"v_v","query":[3,4],"k":12}},"get_scores":true,"count_limit":-1,"fields":["id"],"limit":12})j", true, 12, {"_score_"}}}) {
    SCOPED_TRACE(c.body);
    auto serial = run(c.body, -2, c.docs);
    EXPECT_EQ(0, serial.spawns);
    for (auto shows : c.shows) EXPECT_NE(std::string::npos, serial.rendered.find(shows)) << shows << " in " << serial.rendered;
    auto adaptive = run(c.body, 0, c.docs);
    EXPECT_EQ(c.adaptive, adaptive.spawns > 0) << adaptive.spawns;
    EXPECT_EQ(serial.rendered, adaptive.rendered);
    auto every = run(c.body, -1, c.docs);
    EXPECT_GT(every.spawns, 0);
    EXPECT_EQ(serial.rendered, every.rendered);
  }
}

// A large segment's counts, domains and metrics are taken in document ranges.
// No mode may change a result, and counts must equal the unsplit ones.
TEST_F(SearchEngineTest, segmentRangesNeverChangeResults) {
  SearchOverridesGuard guard(segmentPartDocs, rankingMinGrainNs);
  rankingMinGrainNs = 1;
  CollectionHelper helper("segment_ranges");
  // Remembered counts and sets would answer the repeated requests.
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  std::mt19937 rng(7);
  std::vector<Doc> docs;
  for (int i = 0; i < 30001; i++) {
    std::string body = "all";
    if (rng() % 2) body += " aa";
    if (rng() % 3 == 0) body += " bb";
    if (rng() % 3 == 0) body += " aa bb";
    if (i > 29500) body += " tail";
    if (i % 41 == 0) body += " few";  // so few that their set is an array
    double price = std::exp((double)(rng() % 1000) / 90.0);
    if (rng() % 5 == 0) {  // no values
      docs.push_back(flatdoc("id", std::to_string(i), "body_t", body, "n_i", (int64_t)(rng() % 100000)));
    } else {
      docs.push_back(flatdoc("id", std::to_string(i), "body_t", body, "n_i", (int64_t)(rng() % 100000),
          "price_d", price, "m_is", std::vector<int64_t>{(int64_t)(rng() % 50), (int64_t)(rng() % 9000)}));
    }
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  struct Run { std::string rendered; int64_t spawns; };
  auto run = [&](std::string_view body, int32_t maxParallel) {
    TaskSpawnCounter spawns;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(body, req->rawRequest(), req->mr);
    req->collection("segment_ranges").execute(maxParallel);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    if (!req->ok() || req->responses.size() != 1) return Run{"", spawns.count()};
    glz::generic_sorted_u64 json;
    EXPECT_FALSE(glz::read_json(json, renderSearchResponseBody(req->responses[0]->proto)));
    return Run{glz::write_json(json).value(), spawns.count()};
  };
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  // Whether a request is split (-1 publishes ranges of the only segment), and
  // whether its result may round differently from an unsplit fold.
  struct Case { std::string_view body; bool split; bool rounds; int32_t partDocs = 4096; };
  auto check = [&] {
    for (const Case& c : std::initializer_list<Case>{
        {R"j({"query":"body_t:aa body_t:bb","limit":0,"count_limit":-1})j", true, false},
        {R"j({"query":"body_t:aa AND body_t:bb","limit":0,"count_limit":-1})j", true, false},
        {R"j({"query":"body_t:\"aa bb\"","limit":0,"count_limit":-1})j", true, false},
        {R"j({"query":"body_t:\"bb aa\"","limit":5,"count_limit":-1,"get_scores":true,"fields":["id"]})j", true, false},
        {R"j({"query":"body_t:aa body_t:bb","limit":5,"count_limit":-1,"get_scores":true,"fields":["id"]})j", true, false},
        {R"j({"query":"body_t:tail body_t:zz","limit":0,"count_limit":-1})j", false, false},
        {R"j({"query":"body_t:aa body_t:bb","limit":0,"count_limit":-1,"ops":{"n":{"expr_op":"sum(n_i)"},
            "m":{"expr_op":"max(max(m_is))"},"c":{"expr_op":"sum(count(m_is))"},"f":{"field_facet":{"field":"m_is","limit":3}}}})j", true, false},
        {R"j({"query":"body_t:\"aa bb\"","limit":0,"count_limit":-1,"ops":{"n":{"expr_op":"sum(n_i)"},
            "lo":{"expr_op":"min(price_d)"}}})j", true, false},
        {R"j({"query":"body_t:tail","limit":0,"count_limit":-1,"ops":{"n":{"expr_op":"sum(n_i)"}}})j", false, false},
        {R"j({"query":"*:*","limit":0,"count_limit":-1,"ops":{"n":{"expr_op":"sum(n_i * 2)"},"m":{"expr_op":"sum(max(m_is))"},
            "u":{"expr_op":"cardinality(n_i)"}}})j", true, false},
        {R"j({"query":"*:*","limit":0,"count_limit":-1,"ops":{"s":{"expr_op":"sum(price_d)"},"a":{"expr_op":"avg(price_d * n_i)"},
            "n":{"expr_op":"sum(n_i)"}}})j", true, true},
        {R"j({"query":"*:*","limit":0,"count_limit":-1,"ops":{"bad":{"expr_op":"sum(exp(price_d))"},"n":{"expr_op":"sum(n_i)"}}})j", true, false},
        {R"j({"query":"body_t:aa","limit":0,"count_limit":-1,"ops":{"s":{"expr_op":"sum(price_d)"},"a":{"expr_op":"avg(price_d * n_i)"}}})j",
            true, true},
        {R"j({"query":"body_t:few","limit":0,"count_limit":-1,"ops":{"n":{"expr_op":"sum(n_i)"},"lo":{"expr_op":"min(price_d)"},
            "m":{"expr_op":"sum(max(m_is))"}}})j", true, false, 64}}) {
      SCOPED_TRACE(c.body);
      segmentPartDocs = 1 << 17;
      auto whole = run(c.body, -1);
      segmentPartDocs = c.partDocs;
      auto serial = run(c.body, -2);
      auto every = run(c.body, -1);
      EXPECT_EQ(0, serial.spawns);
      EXPECT_EQ(c.split, every.spawns > whole.spawns) << every.spawns << " after " << whole.spawns;
      EXPECT_NE("", serial.rendered);
      EXPECT_EQ(serial.rendered, every.rendered);
      EXPECT_EQ(serial.rendered, run(c.body, 0).rendered);
      EXPECT_EQ(serial.rendered, run(c.body, 1).rendered);
      if (!c.rounds) { EXPECT_EQ(whole.rendered, serial.rendered); }
    }
  };
  check();
  std::vector<std::string> gone;
  for (int i = 0; i < 30001; i += 7) gone.push_back(std::to_string(i));
  ASSERT_TRUE(helper.deleteByIds(gone, UpdateMessage::COMMIT).success);
  check();
}

TEST_F(SearchEngineTest, rankingStreamsPreserveScoresAndCounts) {
  SearchOverridesGuard overrides(segmentPartDocs, rankingMinGrainNs);
  segmentPartDocs = 4096;
  rankingMinGrainNs = 1;
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 8);
  CollectionHelper helper("ranking_streams");
  auto& readers = helper.getIndexWriter()->snapshots.readers;
  readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0});
  constexpr int32_t count = 6 * 4096;
  std::vector<Doc> docs;
  docs.reserve(count);
  for (int32_t i = 0; i < count; i++) {
    std::string body = i % 3 == 0 ? "alpha alpha beta" : "alpha beta gamma";
    body += i >= 4091 && i < 4112 ? " ties" : " fill";
    body += i >= count - 50 ? " tailword" : i % 11 == 0 ? " alphz" : " fill";
    auto gate = i % 41 == 0 ? "sparse" : i % 2 == 0 ? "dense" : "other";
    docs.push_back(flatdoc("id", std::to_string(i), "body_t", body, "gate_s", gate));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, readers.getReader()->segments().size());

  struct Case {
    std::string_view query;
    int limit;
    std::optional<int> countLimit = std::nullopt;
    std::string_view filter = {};
  };
  struct Ranked {
    std::vector<std::pair<std::string, uint32_t>> hits;
    std::optional<int64_t> found;
    bool foundGte;
    bool foundEstimated;
    bool operator==(const Ranked&) const = default;
  };
  auto run = [&](const Case& c, int parallel, std::stop_token stop = {}) -> std::optional<Ranked> {
    TopDocsFilterFoldGuard externalFilter(!c.filter.empty());
    auto req = localReq(helper.getSearchEngine());
    req->control.setStopToken(stop);
    req->collection("ranking_streams");
    auto& top = req->topDocs("q").exprQuery(c.query).limit(c.limit).getScores().fields({"id"});
    if (c.countLimit) top.countLimit(*c.countLimit);
    if (!c.filter.empty()) top.matchFilter("gate_s", c.filter);
    req->execute(parallel);
    if (!req->ok()) return std::nullopt;
    const auto* result = req->docList("q");
    Ranked ranked{{}, result->found, result->found_gte, result->found_estimated};
    const auto& ids = std::get<api::ColStr>(result->columns.at("id").kind).v;
    const auto& scores = std::get<api::ColFloat>(result->columns.at("_score_").kind).v;
    for (size_t i = 0; i < ids.size(); i++) ranked.hits.emplace_back(ids[i], std::bit_cast<uint32_t>(scores[i]));
    return ranked;
  };
  const Case any{"body_t:(alpha beta gamma)", 10};
  auto compare = [&] {
    for (const Case& c : {Case{"body_t:alpha", 1}, any,
                         Case{"body_t:(alpha AND beta)", 1000},
                         Case{"body_t:ties", 10}, Case{"body_t:tailword", 10},
                         Case{any.query, 10, -1}, Case{any.query, 10, 50},
                         Case{any.query, 10, -1, "dense"}, Case{any.query, 10, -1, "sparse"},
                         Case{"body_t:(alphx~1 beta)", 10}}) {
      SCOPED_TRACE(::testing::Message() << c.query << " " << c.filter << " " << c.limit);
      auto expected = run(c, 1);
      ASSERT_TRUE(expected);
      ASSERT_FALSE(expected->hits.empty());
      for (int parallel : {0, -1, -2}) EXPECT_EQ(expected, run(c, parallel)) << parallel;
    }
  };
  compare();
  auto tied = run(Case{"body_t:ties", 10}, 1);
  ASSERT_TRUE(tied);
  ASSERT_EQ(10u, tied->hits.size());
  EXPECT_EQ("4100", tied->hits.back().first);
  EXPECT_EQ(tied->hits.front().second, tied->hits.back().second);

  const Case cached{"body_t:(alpha beta) -gate_s:dense", 10};
  auto cachedWhole = run(cached, 1);
  ASSERT_TRUE(cachedWhole);
  uint64_t cachedOpened = fanoutRankingStreamsOpened.load();
  uint64_t cachedVetoes = fanoutRankingVetoes.load();
  EXPECT_EQ(cachedWhole, run(cached, -1));
  EXPECT_EQ(cachedOpened, fanoutRankingStreamsOpened.load());
  EXPECT_GT(fanoutRankingVetoes.load(), cachedVetoes);

  auto expected = run(any, 1);
  ASSERT_TRUE(expected);
  uint64_t opened = fanoutRankingStreamsOpened.load();
  uint64_t searches = fanoutParallelSearches.load();
  std::mutex threadsMutex;
  std::set<std::thread::id> rankingThreads;
  auto noteThread = [&](void*, void*, void*) -> void* {
    std::lock_guard lock(threadsMutex);
    rankingThreads.insert(std::this_thread::get_id());
    return nullptr;
  };
  Signal::listen("rankingStreamOpened", noteThread);
  Signal::listen("rankingOwnerStart", [&](void*, void*, void*) -> void* {
    noteThread(nullptr, nullptr, nullptr);
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (fanoutRankingStreamsOpened.load() == opened && std::chrono::steady_clock::now() < until) {
      std::this_thread::yield();
    }
    EXPECT_GT(fanoutRankingStreamsOpened.load(), opened);
    return nullptr;
  });
  EXPECT_EQ(expected, run(any, 0));
  Signal::unlisten("rankingOwnerStart");
  Signal::unlisten("rankingStreamOpened");
  EXPECT_GT(fanoutRankingStreamsOpened.load(), opened);
  EXPECT_GT(rankingThreads.size(), 1u);
  EXPECT_EQ(searches + 1, fanoutParallelSearches.load());

  opened = fanoutRankingStreamsOpened.load();
  uint64_t published = fanoutPublishedStreams.load();
  std::atomic<bool> done = false;
  Signal::listen("rankingStreamStart", [&](void*, void*, void*) -> void* {
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!done.load() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    EXPECT_TRUE(done.load());
    return nullptr;
  });
  Signal::listen("rankingOwnerDone", [&](void*, void*, void*) -> void* { done = true; return nullptr; });
  EXPECT_EQ(expected, run(any, -1));
  Signal::unlisten("rankingStreamStart");
  Signal::unlisten("rankingOwnerDone");
  EXPECT_GT(fanoutPublishedStreams.load(), published);
  EXPECT_EQ(fanoutRankingStreamsOpened.load(), opened);

  Signal::listen("rankingOwnerDone", [](void*, void*, void*) -> void* { throw RequestError("ranking owner failed"); });
  EXPECT_FALSE(run(any, -1));
  Signal::unlisten("rankingOwnerDone");

  Signal::listen("rankingStreamOpened", [](void*, void*, void*) -> void* { throw RequestError("ranking stream failed"); });
  EXPECT_FALSE(run(any, -1));
  Signal::unlisten("rankingStreamOpened");
  EXPECT_EQ(expected, run(any, -1));

  std::stop_source stop;
  Signal::listen("rankingStreamStart", [&](void*, void*, void*) -> void* { stop.request_stop(); return nullptr; });
  EXPECT_FALSE(run(any, -1, stop.get_token()));
  Signal::unlisten("rankingStreamStart");
  EXPECT_EQ(expected, run(any, -1));

  auto deleted = helper.deleteByIds({"3", "4096", "8191", "16384"}, UpdateMessage::COMMIT);
  ASSERT_TRUE(deleted.success);
  compare();
}

TEST_F(SearchEngineTest, expansionStreamsKeepTheirSourceAcrossReopens) {
  SearchOverridesGuard overrides(segmentPartDocs, MultiTermQuery::Weight::maxLazyStateBytes,
                                 MultiTermQuery::disableTruthfulCostForTests, rankingMinGrainNs);
  segmentPartDocs = 4096;
  rankingMinGrainNs = 1;
  MultiTermQuery::Weight::maxLazyStateBytes = 0;
  MultiTermQuery::disableTruthfulCostForTests = true;
  WholeMembershipPlanGuard noWholeMembership(true);
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 8);
  CollectionHelper helper("expansion_source");
  auto& readers = helper.getIndexWriter()->snapshots.readers;
  std::vector<Doc> docs;
  std::vector<std::string> gone;
  for (int i = 0; i < 6 * 4096; i++) {
    auto id = std::to_string(i);
    if (i % 4 == 0) gone.push_back(id);
    auto text = i % 4 == 0 ? "pioneer pilot" : i % 4 == 1 ? "apple t" : "t";
    if (i < segmentPartDocs && i % 4 != 0 && i % 31 != 0) text = "apple";
    docs.push_back(flatdoc("id", id, "body_un", text));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteByIds(gone, UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, readers.getReader()->segments().size());

  auto coldCache = [&] {
    readers.testSetFilterCache(std::make_shared<FilterCache>(
        FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1}));
    return readers.getReader();
  };
  auto run = [&](std::string_view query, int limit, int parallel) {
    coldCache();
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->collection("expansion_source").topDocs("q").exprQuery(query)
        .limit(limit).getScores().fields({"id"});
    if (!limit) top.countLimit(-1);
    req->execute(parallel);
    return req;
  };
  for (auto query : {"body_un:(+t p*)", "body_un:(t OR p*)"}) {
    SCOPED_TRACE(query);
    auto serial = run(query, 10, -2);
    ASSERT_OK(serial);
    uint64_t opened = fanoutRankingStreamsOpened.load();
    Signal::listen("rankingOwnerStart", [&](void*, void*, void*) -> void* {
      auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (fanoutRankingStreamsOpened.load() == opened && std::chrono::steady_clock::now() < until) {
        pollReadRequest();
        std::this_thread::yield();
      }
      return nullptr;
    });
    auto stop = scope_guard([] { Signal::unlisten("rankingOwnerStart"); });
    for (int mode : {-1, 0}) {
      SCOPED_TRACE(mode);
      opened = fanoutRankingStreamsOpened.load();
      auto parallel = run(query, 10, mode);
      EXPECT_GT(fanoutRankingStreamsOpened.load(), opened);
      EXPECT_OK(parallel);
      if (parallel->ok()) {
        EXPECT_EQ(renderSearchResponseBody(serial->responses[0]->proto),
                  renderSearchResponseBody(parallel->responses[0]->proto));
      }
    }
  }

  using Use = Query::ExecutionUse;
  using Answer = Query::ScorerSupplier::BulkAnswer;
  constexpr int32_t scored = Query::NEED_SCORES | Query::ALLOW_PRUNING;
  {
    SCOPED_TRACE("late exact scorer for t OR p*");
    auto reader = coldCache();
    auto& segment = reader->segments()[0];
    FilterKeyContext keys{.schemaGen = reader->schema()->gen_, .timeZone = {}};
    MemPool pool;
    Query::Context context(pool, *reader, {}, nullptr, keys);
    TermQuery term("body_un", "t");
    PrefixQuery prefix("body_un", "p");
    Query* clauses[] = {&term, &prefix};
    BooleanQuery query({}, clauses, {}, {});
    auto* weight = query.createWeight(context, scored);
    auto* owner = weight->scorerSupplier(pool, segment);
    auto plan = owner->planBulk(Use::SCORED_WINDOWS, {});
    ASSERT_EQ(Answer::YES, plan.available);
    auto* bulk = owner->buildBulk(pool, plan);
    ASSERT_NE(nullptr, bulk);
    ASSERT_TRUE(bulk->supportsExactCandidateScoring());
    auto* late = weight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, late);
    auto exact = late->planBulk(Use::EXACT_CANDIDATE_SCORING, {});
    EXPECT_EQ(Answer::YES, exact.supportsExactCandidateScoring);
  }

  for (auto text : {"p", "m"}) {
    SCOPED_TRACE(text);
    auto serial = run(std::format("body_un:{}*", text), 0, -2);
    ASSERT_OK(serial);
    EXPECT_EQ(0, serial->getMatchCount("q"));
    auto parallel = run(std::format("body_un:{}*", text), 0, -1);
    EXPECT_OK(parallel);
    if (parallel->ok()) {
      EXPECT_EQ(0, parallel->getMatchCount("q"));
    }

    auto reader = coldCache();
    auto& segment = reader->segments()[0];
    FilterKeyContext keys{.schemaGen = reader->schema()->gen_, .timeZone = {}};
    MemPool pool;
    Query::Context context(pool, *reader, {}, nullptr, keys);
    PrefixQuery prefix("body_un", text);
    auto* weight = prefix.createWeight(context, scored);
    auto* supplier = weight->scorerSupplier(pool, segment);
    Query::ScorerSupplier::BulkScorerContext counting;
    counting.expectedConsumption.drains = true;
    auto plan = supplier->planBulk(Use::COUNT_WINDOWS, counting);
    ASSERT_EQ(Answer::YES, plan.available);
    auto* bulk = supplier->buildBulk(pool, plan);
    ASSERT_NE(nullptr, bulk);
    std::atomic<bool> claimed = false;
    Signal::listen("countStreamClaimed", [&](void*, void*, void*) -> void* {
      claimed = true;
      return nullptr;
    });
    Signal::listen("countOwnerStart", [&](void*, void*, void*) -> void* {
      auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!claimed && std::chrono::steady_clock::now() < until) std::this_thread::yield();
      return nullptr;
    });
    auto stop = scope_guard([] {
      Signal::unlisten("countOwnerStart");
      Signal::unlisten("countStreamClaimed");
    });
    FanoutScope scope(nullptr, FanoutPolicy::EVERY);
    int64_t count = -1;
    EXPECT_NO_THROW(count = QueryPrep::countMatches(&scope, weight, segment, supplier->cost(), {.bulk = bulk},
                                                  segment.liveDocSet(), nullptr, counting));
    EXPECT_EQ(0, count);
    EXPECT_TRUE(claimed);
  }

  {
    SCOPED_TRACE("another request publishes between opens");
    auto reader = coldCache();
    auto& segment = reader->segments()[0];
    FilterKeyContext keys{.schemaGen = reader->schema()->gen_, .timeZone = {}};
    MemPool pool;
    Query::Context context(pool, *reader, {}, nullptr, keys);
    PrefixQuery prefix("body_un", "p");
    auto* weight = prefix.createWeight(context, scored);
    auto* owner = weight->scorerSupplier(pool, segment);
    auto* use = context.getFilterUse(prefix, FilterCache::AdmissionLane::EXPANSION);
    ASSERT_FALSE(use->look(0));
    {
      MemPool otherPool;
      Query::Context other(otherPool, *reader, {}, nullptr, keys);
      auto* otherWeight = prefix.createWeight(other, 0);
      ASSERT_NE(nullptr, otherWeight->createScorer(otherPool, segment));
    }
    ASSERT_TRUE(use->look(0));
    auto buildContext = owner->makePlanContext(Query::Demand{});
    ASSERT_NE(nullptr, owner->resolve(pool, buildContext)->build(pool));
    auto* reopened = weight->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, reopened);
    EXPECT_NE(nullptr, reopened->resolve(pool, buildContext)->build(pool));

    // A later request starts from the live cached set, but raw opens still see deletes.
    MemPool retainedPool;
    Query::Context retained(retainedPool, *reader, {}, nullptr, keys);
    auto* retainedWeight = prefix.createWeight(retained, scored);
    auto* cachedSupplier = retainedWeight->scorerSupplier(retainedPool, segment);
    ASSERT_NE(nullptr, cachedSupplier);
    auto* cached = cachedSupplier->exactDocSet();
    ASSERT_NE(nullptr, cached);
    EXPECT_EQ(0, cached->card());
    auto* raw = retainedWeight->scorerSupplier(retainedPool, segment, Query::SupplierExecutionMode::RAW_MEMBERSHIP);
    ASSERT_NE(nullptr, raw);
    EXPECT_NE(nullptr, raw->resolve(retainedPool, buildContext)->build(retainedPool));
    auto* cachedAgain = retainedWeight->scorerSupplier(retainedPool, segment);
    ASSERT_NE(nullptr, cachedAgain);
    EXPECT_EQ(cached, cachedAgain->exactDocSet());
  }
}

// A failure elsewhere in the request drops the unstarted ranges of a split
// count. What was counted by then must not be remembered for the query.
TEST_F(SearchEngineTest, cancelledSplitCountIsNotRemembered) {
  SearchOverridesGuard guard(segmentPartDocs);
  segmentPartDocs = 4096;
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  oneapi::tbb::global_control width(oneapi::tbb::global_control::max_allowed_parallelism, 8);
  CollectionHelper helper("cancelled_count");
  auto& readers = helper.getIndexWriter()->snapshots.readers;
  readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0});
  int n = 0;
  for (int size : {30001, 50, 50}) {
    std::vector<Doc> docs;
    for (int i = 0; i < size; i++, n++) {
      docs.push_back(flatdoc("id", std::to_string(n), "body_t", std::string(i % 2 ? "aa" : "bb") + (i % 3 ? " cc" : " dd")));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  SkipStatsGuard stats;  // emits topDocsCollector
  auto count = [&](int32_t maxParallel) -> int64_t {
    auto req = localReq(helper.getSearchEngine());
    req->collection("cancelled_count").topDocs("q").exprQuery("body_t:(aa cc)").countLimit().limit(0);
    req->execute(maxParallel);
    return req->ok() ? req->getMatchCount("q") : -1;
  };
  int64_t expected = count(1);  // The query is now known to the cache.
  ASSERT_GT(expected, 0);

  // The large segment starts its count only once another segment has failed.
  std::atomic<bool> entered = false, cancelled = false;
  Signal::listen("topDocsCollector", [&](void* payload, void*, void*) -> void* {
    bool large = static_cast<SkipStats::CollectorSelection*>(payload)->maxDoc > 50;
    if (large) entered = true;
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto ready = [&] { return large ? oneapi::tbb::is_current_task_group_canceling() : entered.load(); };
    while (!ready() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    if (!large) throw RequestError("another segment failed");
    cancelled = ready();
    return nullptr;
  });
  int64_t failed = count(-1);
  Signal::unlisten("topDocsCollector");
  EXPECT_EQ(-1, failed);
  EXPECT_TRUE(cancelled);
  EXPECT_EQ(expected, count(1));
  EXPECT_EQ(expected, count(0));
}
