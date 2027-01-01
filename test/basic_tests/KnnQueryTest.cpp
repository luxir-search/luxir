// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/RaBitQuantizer.h>

#include <array>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/QueryShape.h"
#include "luxir/query/RaBitQScorer.h"
#include "luxir/reader/VectorAuxReader.h"
#include "luxir/query/VectorEngine.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/DomainVariantPlan.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/value/ValueExprParser.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/LuxirTest.h"
#include "test/TaskSpawnCounter.h"
#include "test/TestUtils.h"
#include "test/KnnTestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace api = luxir::api;
namespace build = luxir::api::build;

// Test engines wrapping the production flat engine via
// KnnQuery::engineWrapperForTests.  Real VectorEngine implementations (scores
// come from real searches over the real index), reshaped into result patterns
// future engines will produce, so the host deepen loop's union / rescore /
// sort / collapse logic is exercised without an IVF build.

// PQ shape: approximate scores.  Quantizes each exact score down to a coarse
// half-unit bucket and inverts the order within each bucket (ascending true
// score), then marks the result approximate.  Any host path that trusts the
// engine order or skips the full-precision column rescore returns wrong
// docs / scores.
class QuantizingEngine final : public VectorEngine {
  VectorEngine& inner;

public:
  explicit QuantizingEngine(VectorEngine& inner) noexcept : inner(inner) {}

  VectorSearchResult search(const VectorSearchRequest& request) override {
    VectorSearchResult result = inner.search(request);
    for (auto& hit : result.hits) {
      hit.score = std::floor(hit.score * 2.0f) / 2.0f;
    }
    // Reverse then stable-sort by bucket: still engine-score-desc as the
    // contract requires, but ascending-by-exact-score within each bucket.
    std::reverse(result.hits.begin(), result.hits.end());
    std::stable_sort(result.hits.begin(), result.hits.end(),
                     [](const VectorEngineHit& a, const VectorEngineHit& b) {
                       return a.score > b.score;
                     });
    result.scoresAreExact = false;
    return result;
  }
};

// Mixed-exactness merge shape (the flat+IVF composition the composite engine
// produces): hits from exactSeg keep deliberately shifted scores and are
// claimed exact via exactSegOrds; all other segments' scores are quantized to
// coarse buckets and arrive approximate.  The shift is a tracer: a host that
// re-rescores exact-claimed hits erases it, while a host honoring
// exactSegOrds must surface it in the response scores.
class PartiallyExactEngine final : public VectorEngine {
  VectorEngine& inner;
  int32_t exactSeg;
  float shift;

public:
  PartiallyExactEngine(VectorEngine& inner, int32_t exactSeg, float shift) noexcept
    : inner(inner), exactSeg(exactSeg), shift(shift) {}

  VectorSearchResult search(const VectorSearchRequest& request) override {
    VectorSearchResult result = inner.search(request);
    for (auto& hit : result.hits) {
      if (hit.segOrd == exactSeg) {
        hit.score += shift;
      } else {
        hit.score = std::floor(hit.score * 2.0f) / 2.0f;
      }
    }
    std::stable_sort(result.hits.begin(), result.hits.end(),
                     [](const VectorEngineHit& a, const VectorEngineHit& b) {
                       return a.score > b.score;
                     });
    result.scoresAreExact = false;
    result.exactSegOrds.assign(1, exactSeg);
    return result;
  }
};

// Observe production rounds without replacing allocation, scoring or selection.
struct RecordedVectorRound {
  double target;
  VectorSearchRound kind;
  VectorSearchResult result;
  int64_t eligibleCount = 0;
  const uint8_t* eligibleData = nullptr;
};

class RecordingVectorEngine final : public VectorEngine {
  VectorEngine& inner;
  std::vector<RecordedVectorRound>& rounds;
public:
  RecordingVectorEngine(VectorEngine& inner, std::vector<RecordedVectorRound>& rounds)
      : inner(inner), rounds(rounds) {}
  VectorSearchResult search(const VectorSearchRequest& request) override {
    auto result = inner.search(request);
    int64_t eligibleCount = 0;
    for (auto bits : request.eligible) for (uint8_t byte : bits) eligibleCount += std::popcount(byte);
    rounds.push_back({request.scanFraction, request.round, result, eligibleCount,
        request.eligible.empty() ? nullptr : request.eligible[0].data()});
    return result;
  }
};

class KnnQueryTest : public LuxirTest {
protected:
  SmallIvfQueryGuard smallIvf;
  struct TopDocsFilterFoldGuard {
    bool saved;

    explicit TopDocsFilterFoldGuard(bool disabled)
      : saved(disableTopDocsFilterFold) {
      disableTopDocsFilterFold = disabled;
    }
    ~TopDocsFilterFoldGuard() {
      disableTopDocsFilterFold = saved;
    }
  };

  struct MaxKnnCandidatesGuard {
    int64_t saved;
    explicit MaxKnnCandidatesGuard(int64_t value) : saved(KnnQuery::maxKnnCandidates) {
      KnnQuery::maxKnnCandidates = value;
    }
    ~MaxKnnCandidatesGuard() {
      KnnQuery::maxKnnCandidates = saved;
    }
  };

  struct EngineWrapperGuard {
    explicit EngineWrapperGuard(
        std::function<std::unique_ptr<VectorEngine>(VectorEngine&)> f) {
      KnnQuery::engineWrapperForTests = std::move(f);
    }
    ~EngineWrapperGuard() {
      KnnQuery::engineWrapperForTests = nullptr;
    }
  };

  struct WholeMembershipPlanGuard {
    bool saved;

    explicit WholeMembershipPlanGuard(bool disabled)
      : saved(QueryPrep::disableWholeMembershipPlanForTests) {
      QueryPrep::disableWholeMembershipPlanForTests = disabled;
    }
    ~WholeMembershipPlanGuard() {
      QueryPrep::disableWholeMembershipPlanForTests = saved;
    }
  };

  // Shrinks the parallel-task grains so small test corpora still exercise
  // multi-chunk scans and per-segment rescore tasks.  Grain changes
  // scheduling only, never results (chunk boundaries are mode-independent).
  struct ScanGrainGuard {
    int64_t savedScanGrain;
    int64_t savedRescoreGrain;

    ScanGrainGuard(int64_t scanGrainVectors, int64_t rescoreGrainCandidates)
      : savedScanGrain(KnnQuery::scanTaskGrainVectors),
        savedRescoreGrain(KnnQuery::rescoreTaskGrainCandidates) {
      KnnQuery::scanTaskGrainVectors = scanGrainVectors;
      KnnQuery::rescoreTaskGrainCandidates = rescoreGrainCandidates;
    }

    ~ScanGrainGuard() {
      KnnQuery::scanTaskGrainVectors = savedScanGrain;
      KnnQuery::rescoreTaskGrainCandidates = savedRescoreGrain;
    }
  };

  void SetUp() override {
    auto col = luxirNode->getCollection("main");
    col->setSchema(Schema::createDefaultSchema());
  }

  // Install a schema where _v is a vector field with the given metric.
  static void installVecSchema(Collection& col, api::VectorMetric metric,
                               std::optional<api::VectorAnnDef> ann = std::nullopt,
                               int32_t dims = 0) {
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.metric = metric;
    f.ann = ann;
    if (dims > 0) f.dims = dims;
    b.set(col);
  }

  // Install a schema where _v is a COSINE vector field that stores RAW
  // (unnormalized) vectors in the column - the normalize-on-rescore mode.
  static void installVecSchemaCosineRaw(Collection& col,
                                        std::optional<api::VectorAnnDef> ann = std::nullopt,
                                        int32_t dims = 0) {
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.metric = api::VectorMetric::COSINE;
    f.normalize_on_write = false;
    f.ann = ann;
    if (dims > 0) f.dims = dims;
    b.set(col);
  }

  // Install a schema where _vs is a multi-valued vector field with the given metric.
  static void installMultiVecSchema(Collection& col, api::VectorMetric metric,
                                    std::optional<api::VectorAnnDef> ann = std::nullopt,
                                    int32_t dims = 0) {
    SchemaBuilder b;
    auto& f = b.templ("_vs");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.multi = api::FieldDef::MultiMode::DEFAULT;
    f.metric = metric;
    f.ann = ann;
    if (dims > 0) f.dims = dims;
    b.set(col);
  }

  // Configure an existing TopDocs cursor with the standard KNN query plus
  // id/score/number, so tests can assert ordering.  Keeps the legacy param
  // order (field, vec, k, nprobe, refineCandidates, exact, minScanFraction);
  // qb::knn takes (exact, refineCandidates) swapped, handled here.
  static void configKnn(OpCursor& cur, std::string_view field,
                        const std::vector<float>& queryVec, int32_t k,
                        int32_t nprobe = 0, int32_t refineCandidates = 0,
                        bool exact = false, float minScanFraction = 0.0f) {
    cur.getScores().countLimit().fields({"id"});
    cur.rawQuery() = qb::knn(cur.mr(), field, queryVec, k, nprobe, exact,
                             refineCandidates, minScanFraction);
  }

  static std::optional<double> profileNumber(const api::ExecutionProfilePiece& piece, std::string_view field) {
    std::string key = std::string(field) + "=";
    for (auto detail : piece.details) {
      auto pos = detail.find(key);
      if (pos != std::string_view::npos && (pos == 0 || detail[pos - 1] == ' '))
        return std::stod(std::string(detail.substr(pos + key.size())));
    }
    return std::nullopt;
  }

  // Build a TopDocs request with a KNN query for the given field + query
  // vector + k.  Always pulls back "id" so tests can assert ordering.
  static LocalReq* makeKnnReq(LuxirNode& node, std::string_view field,
                              std::vector<float> queryVec, int32_t k,
                              int32_t nprobe = 0, int32_t refineCandidates = 0,
                              bool exact = false, float minScanFraction = 0.0f) {
    auto* lreq = LocalReq::create(node.getSearchEngine());
    auto& cur = lreq->collection("main").topDocs("q");
    configKnn(cur, field, queryVec, k, nprobe, refineCandidates, exact, minScanFraction);
    return lreq;
  }

  static LocalReq* makeKnnFilterReq(
      LuxirNode& node, std::string_view field, std::vector<float> queryVec,
      int32_t k, int32_t nprobe = 0, int32_t refineCandidates = 0,
      bool exact = false, float minScanFraction = 0.0f) {
    auto* lreq = LocalReq::create(node.getSearchEngine());
    auto& cur = lreq->collection("main").topDocs("q");
    cur.allQuery().fields({"id"}).countLimit().limit(-1);
    auto& top = std::get<api::TopDocs>(cur.rawOp().kind);
    auto* filter = build::allocArray(top.filter, 1, cur.mr());
    auto* stored = (api::Query*)cur.mr().allocate(
        sizeof(api::Query), alignof(api::Query));
    new (stored) api::Query(qb::knn(
        cur.mr(), field, queryVec, k, nprobe, exact, refineCandidates,
        minScanFraction));
    filter[0].query = stored;
    return lreq;
  }

  static void addMatchFilter(OpCursor& cur, std::string_view field,
                             std::string_view value) {
    auto& mr = cur.mr();
    auto& td = std::get<api::TopDocs>(cur.rawOp().kind);
    api::Filter* nf = build::allocArray(td.filter, 1, mr);
    auto* q = (api::Query*)mr.allocate(sizeof(api::Query), alignof(api::Query));
    new (q) api::Query(qb::match(mr, field, value));
    nf[0].query = q;
  }

  // Pull "id" out of a search response in result order.
  static std::vector<std::string> resultIds(LocalReq& req, std::string_view opName = "q") {
    std::vector<std::string> ids;
    const auto* dl = req.docList(opName);
    if (!dl) return ids;
    const auto* idCol = dl->columns.find("id");
    if (!idCol) return ids;
    const auto* col = std::get_if<api::ColStr>(&idCol->kind);
    if (!col) return ids;
    for (const auto& s : col->v) ids.emplace_back(s);
    return ids;
  }

  // Pull "_score_" out of a search response in result order (parallel to
  // resultIds).  Empty if the request didn't set get_scores.
  static std::vector<float> resultScores(LocalReq& req, std::string_view opName = "q") {
    std::vector<float> scores;
    const auto* dl = req.docList(opName);
    if (!dl) return scores;
    const auto* scoreCol = dl->columns.find("_score_");
    if (!scoreCol) return scores;
    const auto* col = std::get_if<api::ColFloat>(&scoreCol->kind);
    if (!col) return scores;
    for (float v : col->v) scores.push_back(v);
    return scores;
  }
};

// Basic ordering: query nearest the first stored vector -> that doc lands at
// the top, scores monotonically decreasing for further-away docs.
//
// Interleaves docs *without* the vector field so the column is sparse -
// exercises valueRank -> docRank lookup (without the lookup, the FAISS-id of
// the second vector would map to docRank 1, which is a no-vector doc).
TEST_F(KnnQueryTest, boundedDefaultHeadroomAndClamping) {
  constexpr int64_t unlimited = std::numeric_limits<int64_t>::max();
  for (auto [k, expected] : {std::pair{1, 40}, {10, 129}, {50, 417},
                            {100, 722}, {1000, 4792}}) {
    EXPECT_EQ(KnnQuery::boundedDefaultCandidates(k, unlimited), expected);
    EXPECT_EQ(KnnQuery::boundedDefaultCandidates(k, expected - 1), expected - 1);
  }
  EXPECT_EQ(KnnQuery::boundedDefaultCandidates(10, 3), 3);
  EXPECT_EQ(KnnQuery::boundedDefaultCandidates(unlimited - 1, unlimited), unlimited);
}

TEST_F(KnnQueryTest, basicOrdering) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  // Mix of vector docs ("a","b","c","d") and bare-id docs ("g1","g2","g3").
  // Doc-rank order: a, g1, b, g2, c, g3, d.  Value-rank order (ranks of docs
  // with vectors): a=0, b=1, c=2, d=3.  If the code mistakenly used valueRank
  // as docRank, it would return ids "a","b","c" - which happen to be wrong
  // (the doc at rank 1 is "g1", not "b").
  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{1, 0, 0, 0}));
  h.index(flatdoc("id", std::string("g1")));
  h.index(flatdoc("id", std::string("b"), "embedding_v", std::vector<float>{0, 1, 0, 0}));
  h.index(flatdoc("id", std::string("g2")));
  h.index(flatdoc("id", std::string("c"), "embedding_v", std::vector<float>{0, 0, 1, 0}));
  h.index(flatdoc("id", std::string("g3")));
  h.index(flatdoc("id", std::string("d"), "embedding_v", std::vector<float>{0, 0, 0, 1}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {1, 0, 0, 0}, 3);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 3);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "a");  // exact match - distance 0
  // The other three vector docs are equidistant (d^2 = 2 each).  Just check
  // they're all from the vector set, not a no-vector doc.
  std::set<std::string> withVec{"a", "b", "c", "d"};
  for (const auto& id : ids) {
    EXPECT_TRUE(withVec.count(id)) << "result '" << id << "' must be a vector doc";
  }

  req->done();
}

TEST_F(KnnQueryTest, zeroBoostKeepsKnnMatchSetAndZeroesScores) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{0, 0}));
  h.index(flatdoc("id", std::string("b"), "embedding_v", std::vector<float>{1, 0}));
  h.index(flatdoc("id", std::string("c"), "embedding_v", std::vector<float>{2, 0}));
  h.index(flatdoc("id", std::string("d"), "embedding_v", std::vector<float>{3, 0}));
  h.commit({"*"});

  auto* baseline = makeKnnReq(*luxirNode, "embedding_v", {0, 0}, 3);
  baseline->execute();
  ASSERT_TRUE(baseline->ok()) << baseline->errorMsg();
  auto expectedIds = resultIds(*baseline);

  auto* zero = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = zero->collection("main").topDocs("q");
  cur.getScores().countLimit().fields({"id"});
  auto knn = qb::knn(cur.mr(), "embedding_v", {0, 0}, 3);
  cur.rawQuery() = qb::boost(cur.mr(), knn, 0.0f);
  zero->execute();
  ASSERT_TRUE(zero->ok()) << zero->errorMsg();
  EXPECT_EQ(expectedIds, resultIds(*zero));
  auto scores = resultScores(*zero);
  ASSERT_EQ(expectedIds.size(), scores.size());
  for (float score : scores) EXPECT_FLOAT_EQ(0.0f, score);

  baseline->done();
  zero->done();
}

// Multi-segment: each segment contributes its share to the top-K, and the
// FAISS-id -> (segment, docRank) mapping is correct.  Interleaves no-vector
// docs in seg0 and seg1 so the per-segment columns are sparse - surfaces
// off-by-one if the valueRank -> docRank lookup is wrong on a per-segment
// basis (different segments have different sparse layouts).
TEST_F(KnnQueryTest, multiSegment) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  // Segment 0: vec, no-vec, vec.  s0_a at docRank 0, s0_b at docRank 2.
  h.index(flatdoc("id", std::string("s0_a"), "embedding_v", std::vector<float>{1.0f, 0, 0}));
  h.index(flatdoc("id", std::string("s0_g")));
  h.index(flatdoc("id", std::string("s0_b"), "embedding_v", std::vector<float>{0.9f, 0.1f, 0}));
  h.commit();

  // Segment 1: no-vec, vec, vec.  s1_a at docRank 1, s1_b at docRank 2.
  h.index(flatdoc("id", std::string("s1_g")));
  h.index(flatdoc("id", std::string("s1_a"), "embedding_v", std::vector<float>{0, 1.0f, 0}));
  h.index(flatdoc("id", std::string("s1_b"), "embedding_v", std::vector<float>{0.1f, 0.9f, 0}));
  h.commit();

  // Segment 2: dense (only vector docs).
  h.index(flatdoc("id", std::string("s2_a"), "embedding_v", std::vector<float>{0, 0, 1.0f}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {1, 0, 0}, 3);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 3);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 3u);
  // The two closest are seg0's docs; third is the seg1 [0.1, 0.9, 0] (closer
  // than [0, 1, 0] or seg2's vector).  We assert the set rather than order
  // since within-segment results land in docId order, not score order, in
  // the response (TopDocsReq sorts by score globally - verify "s0_a" is #1).
  EXPECT_EQ(ids[0], "s0_a");
  std::set<std::string> got(ids.begin(), ids.end());
  EXPECT_TRUE(got.count("s0_a"));
  EXPECT_TRUE(got.count("s0_b"));
  EXPECT_TRUE(got.count("s1_b"));

  req->done();
}

TEST_F(KnnQueryTest, routedFilterRepreparesTopKForSidewaysFacet) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", "a", "brand_s", "acme", "embedding_v",
                  std::vector<float>{1, 0, 0}));
  h.index(flatdoc("id", "d", "brand_s", "acme", "embedding_v",
                  std::vector<float>{0, 1, 0}));
  h.commit();
  h.index(flatdoc("id", "b", "brand_s", "beta", "embedding_v",
                  std::vector<float>{0.99f, 0.01f, 0}));
  h.index(flatdoc("id", "c", "brand_s", "beta", "embedding_v",
                  std::vector<float>{0.98f, 0.02f, 0}));
  h.commit();
  ASSERT_EQ(2u, h.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  auto request = localReq(luxirNode->getSearchEngine());
  auto& top = request->collection("main").topDocs("q")
      .countLimit().fields({"id"}).limit(2);
  top.rawQuery() = qb::knn(top.mr(), "embedding_v", {1, 0, 0}, 2);
  top.facet("brands", "brand_s").limit(-1);
  top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
  int64_t prepares = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(2, request->getMatchCount());
  EXPECT_EQ((std::vector<std::string>{"a", "d"}), resultIds(*request));
  const auto& result = *request->docList("q")->ops.at("brands")->facetResult();
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  ASSERT_EQ(2u, ids.size());
  EXPECT_EQ("acme", ids[0]);
  EXPECT_EQ("beta", ids[1]);
  EXPECT_EQ(1, result.counts[0]);
  EXPECT_EQ(1, result.counts[1]);
  // Carving the default {a,d} top-k would be {acme:2}; the sideways result
  // instead comes from the independently prepared all-brand top-k {a,b}.
  EXPECT_EQ(prepares + 2, KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed));
}

TEST_F(KnnQueryTest, selectedFacetComposesWithDomainSensitiveMain) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", "a", "brand_s", "acme", "embedding_v",
                  std::vector<float>{1, 0, 0}));
  h.index(flatdoc("id", "d", "brand_s", "acme", "embedding_v",
                  std::vector<float>{0, 1, 0}));
  h.index(flatdoc("id", "b", "brand_s", "beta", "embedding_v",
                  std::vector<float>{0.99f, 0.01f, 0}));
  h.commit({"*"});

  auto request = localReq(luxirNode->getSearchEngine());
  auto& top = request->collection("main").topDocs("q")
      .countLimit().limit(0);
  top.rawQuery() = qb::knn(top.mr(), "embedding_v", {1, 0, 0}, 2);
  auto& facet = top.facet("brands", "brand_s").limit(-1);
  auto& rawFacet = std::get<api::FieldFacet>(facet.rawOp().kind);
  auto* selected = build::allocMessage<api::Val>(facet.mr());
  selected->kind = build::arenaStr(facet.mr(), "acme");
  rawFacet.selected = selected;
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(2, request->getMatchCount());
  const auto& result = *request->docList("q")->ops.at("brands")->facetResult();
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  ASSERT_EQ(2u, ids.size());
  EXPECT_EQ("acme", ids[0]);
  EXPECT_EQ("beta", ids[1]);
  EXPECT_EQ(1, result.counts[0]);
  EXPECT_EQ(1, result.counts[1]);
}

TEST_F(KnnQueryTest, resetDomainPreparesKnnInsideFullEligibility) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", "a", "scope_s", "drop", "brand_s", "beta",
                  "embedding_v", std::vector<float>{1, 0, 0}));
  h.index(flatdoc("id", "b", "scope_s", "keep", "brand_s", "acme",
                  "embedding_v", std::vector<float>{0.99f, 0.01f, 0}));
  h.index(flatdoc("id", "c", "scope_s", "keep", "brand_s", "beta",
                  "embedding_v", std::vector<float>{0.98f, 0.02f, 0}));
  h.commit({"*"});

  auto request = localReq(luxirNode->getSearchEngine());
  auto& top = request->collection("main").topDocs("q")
      .allQuery().countLimit().limit(0);
  top.filter(qb::match(top.mr(), "scope_s", "keep"));
  auto& facet = top.facet("brands", "brand_s").limit(-1);
  auto& domain = facet.rawOp().domain.emplace();
  auto* query = (api::Query*) facet.mr().allocate(
      sizeof(api::Query), alignof(api::Query));
  new (query) api::Query(
      qb::knn(facet.mr(), "embedding_v", {1, 0, 0}, 1));
  domain.query = query;
  domain.apply_parent_filters = true;
  auto* filters = build::allocArray(domain.filter, 1, facet.mr());
  filters[0] = qb::match(facet.mr(), "brand_s", "beta");
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(2, request->getMatchCount());
  const auto& result = *request->docList("q")->ops.at("brands")->facetResult();
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  ASSERT_EQ(1u, ids.size());
  EXPECT_EQ("beta", ids[0]);
  EXPECT_EQ(1, result.counts[0]);
}

TEST_F(KnnQueryTest, rootDomainPreparesKnnInsideLocalFilter) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", "a", "brand_s", "acme", "embedding_v",
                  std::vector<float>{1, 0, 0}));
  h.index(flatdoc("id", "b", "brand_s", "beta", "embedding_v",
                  std::vector<float>{0.9f, 0.1f, 0}));
  h.commit({"*"});

  auto request = localReq(luxirNode->getSearchEngine());
  request->collection("main");
  auto& facet = request->facet("brands", "brand_s").limit(-1);
  auto& domain = facet.rawOp().domain.emplace();
  auto* query = (api::Query*) facet.mr().allocate(
      sizeof(api::Query), alignof(api::Query));
  new (query) api::Query(
      qb::knn(facet.mr(), "embedding_v", {1, 0, 0}, 1));
  domain.query = query;
  auto* filters = build::allocArray(domain.filter, 1, facet.mr());
  filters[0] = qb::match(facet.mr(), "brand_s", "beta");
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  const auto& result =
      *request->responses[0]->proto.ops.at("brands")->facetResult();
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  ASSERT_EQ(1u, ids.size());
  EXPECT_EQ("beta", ids[0]);
  EXPECT_EQ(1, result.counts[0]);
}

TEST_F(KnnQueryTest, readerCanonicalDomainSourceRepreparesOutsideLiveFrame) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  FilterCacheConfig config;
  config.maxBytes = 4 * 1024 * 1024;
  config.minSegmentDocs = 0;
  config.admissionThreshold = 1;
  h.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(config);
  h.index(flatdoc("id", "a", "brand_s", "acme", "embedding_v",
                  std::vector<float>{1, 0, 0}));
  h.index(flatdoc("id", "b", "brand_s", "beta", "embedding_v",
                  std::vector<float>{0.9f, 0.1f, 0}));
  h.commit({"*"});
  auto cache = h.getIndexWriter()->snapshots.readers.filterCache;

  auto request = localReq(luxirNode->getSearchEngine());
  request->collection("main");
  auto addDomain = [&](std::string_view name, bool betaOnly) {
    auto& facet = request->facet(name, "brand_s").limit(-1);
    auto& domain = facet.rawOp().domain.emplace();
    auto* query = (api::Query*) facet.mr().allocate(
        sizeof(api::Query), alignof(api::Query));
    new (query) api::Query(
        qb::knn(facet.mr(), "embedding_v", {1, 0, 0}, 1));
    domain.query = query;
    if (betaOnly) {
      auto* filters = build::allocArray(domain.filter, 1, facet.mr());
      filters[0] = qb::match(facet.mr(), "brand_s", "beta");
    }
  };
  addDomain("all_brands", false);
  addDomain("beta_brands", true);
  auto& extra = request->facet("extra_brands", "brand_s").limit(-1);
  auto& extraDomain = extra.rawOp().domain.emplace();
  auto* filters = build::allocArray(extraDomain.filter, 1, extra.mr());
  filters[0] = qb::knn(extra.mr(), "embedding_v", {1, 0, 0}, 1);

  int64_t prepares = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  auto before = cache->counters();
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  // The canonical reset and extra share one value. Beta prepares separately.
  EXPECT_EQ(before.builds + 2, cache->counters().builds);
  EXPECT_EQ(prepares + 2, KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed));
  const auto& all =
      *request->responses[0]->proto.ops.at("all_brands")->facetResult();
  const auto& beta =
      *request->responses[0]->proto.ops.at("beta_brands")->facetResult();
  const auto& extraResult = *request->responses[0]->proto.ops.at("extra_brands")->facetResult();
  EXPECT_EQ("acme", std::get<api::ColStr>(all.bucket_ids->kind).v[0]);
  EXPECT_EQ("beta", std::get<api::ColStr>(beta.bucket_ids->kind).v[0]);
  EXPECT_EQ("acme", std::get<api::ColStr>(extraResult.bucket_ids->kind).v[0]);
}

TEST_F(KnnQueryTest, identicalEffectiveVariantsShareKnnPreparation) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", "a", "brand_s", "acme", "embedding_v",
                  std::vector<float>{1, 0, 0}));
  h.index(flatdoc("id", "b", "brand_s", "beta", "embedding_v",
                  std::vector<float>{0, 1, 0}));
  h.commit({"*"});

  auto request = localReq(luxirNode->getSearchEngine());
  auto& top = request->collection("main").topDocs("q").limit(0);
  top.rawQuery() = qb::knn(top.mr(), "embedding_v", {1, 0, 0}, 2);
  top.facet("brands", "brand_s").limit(-1);
  top.filter(qb::all(), {"brands"});
  int64_t prepares = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(prepares + 1, KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed));
}

TEST_F(KnnQueryTest, forcePrepareCanonicalMainPreparesOnceAcrossVariants) {
  CollectionHelper h("main");
  h.index(flatdoc("id", "a", "text_w", "hit", "brand_s", "acme"));
  h.index(flatdoc("id", "b", "text_w", "hit", "brand_s", "beta"));
  h.commit({"*"});

  auto request = localReq(luxirNode->getSearchEngine());
  request->testForcePrepare = true;
  auto& top = request->collection("main").topDocs("q")
      .matchQuery("text_w", "hit").limit(0);
  top.facet("brands", "brand_s").limit(-1);
  top.filter(qb::match(top.mr(), "brand_s", "acme"), {"brands"});
  int64_t prepares = ForcePrepareQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  request->execute();
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(prepares + 1, ForcePrepareQuery::prepareCallsForTests.load(
      std::memory_order_relaxed));
}

TEST_F(KnnQueryTest, routedPreparedFilterUsesParentBaseDomain) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.getIndexWriter()->setMergeFactor(100);
  for (int32_t i = 0; i < 8; i++) {
    h.index(flatdoc(
        "id", std::to_string(i),
        "color_s", (i & 1) == 0 ? "red" : "blue",
        "embedding_v", std::vector<float>{(float) (8 - i), (float) i, 0}));
    h.commit();
  }
  h.commit({"*"});
  ASSERT_EQ(8u, h.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  auto request = localReq(luxirNode->getSearchEngine());
  auto& top = request->collection("main").topDocs("q")
      .allQuery().countLimit().limit(0);
  top.facet("colors", "color_s").limit(-1);
  top.filter(
      qb::knn(top.mr(), "embedding_v", {1, 0, 0}, 3), {"colors"});
  request->execute(false);

  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(3, request->getMatchCount());
  const auto& docs = *request->docList("q");
  const auto* value = docs.ops.find("colors");
  ASSERT_NE(value, nullptr);
  const auto& facet = std::get<api::FacetResult>((*value)->kind);
  const auto& ids = std::get<api::ColStr>(facet.bucket_ids->kind);
  ASSERT_EQ(2u, ids.v.size());
  std::map<std::string, int64_t> counts;
  for (size_t i = 0; i < ids.v.size(); i++) {
    counts[std::string(ids.v[i])] = facet.counts[i];
  }
  EXPECT_EQ((std::map<std::string, int64_t>{{"blue", 4}, {"red", 4}}),
            counts);
}

// Multi-valued: a doc owns several vectors; FAISS hits must be grouped back to
// the owning doc (one hit per doc, best score) via the valueRank->docId column.
// An interleaved no-vector doc ("g") makes identity (valueRank==docId) resolve a
// vector to the wrong doc, so its absence from the results proves the reverse map
// is used. The delete phase checks that removing a doc excludes all its vectors.
TEST_F(KnnQueryTest, multiValuedGrouping) {
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  // docRank 0: "a" owns the two closest chunks to the query.
  // docRank 1: "g" has no vector (forces real-docId resolution).
  // docRank 2: "b" owns one far chunk.
  // value ranks -> docId: 0->0(a), 1->0(a), 2->2(b).  Identity would mis-map
  // value rank 1 to docId 1 ("g").
  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0.99f, 0, 0}}));
  h.index(flatdoc("id", std::string("g")));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{0, 1, 0}}));
  h.commit({"*"});

  // Only two live docs have vectors, so k=3 returns both distinct docs after
  // collapsing "a"'s two top chunks into one hit.
  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 3);
  req->execute();
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 2u) << "a's two top vectors must collapse to one hit";
  EXPECT_EQ(ids[0], "a");  // best chunk is the exact match
  EXPECT_EQ(ids[1], "b");
  for (const auto& id : ids)
    EXPECT_NE(id, "g") << "no-vector doc must not appear (reverse map mis-resolved?)";
  req->done();

  // Deleting "a" excludes both of its vectors, leaving only "b".
  std::vector<std::string> del{"a"};
  h.deleteByIds(del, UpdateMessage::COMMIT);

  auto* req2 = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 3);
  req2->execute();
  auto ids2 = resultIds(*req2);
  ASSERT_EQ(ids2.size(), 1u);
  EXPECT_EQ(ids2[0], "b");
  req2->done();
}

TEST_F(KnnQueryTest, multiValuedGuaranteesKDocs) {
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  // "a" owns the top 3 vectors.  A k-vectors implementation returns only "a";
  // over-requesting should continue far enough to fill k distinct docs.
  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0.99f, 0, 0}, {0.98f, 0, 0}}));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{0.5f, 0, 0}}));
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{0.4f, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{0.3f, 0, 0}}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 3);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 3);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "a");
  EXPECT_EQ(ids[1], "b");
  EXPECT_EQ(ids[2], "c");

  req->done();
}

TEST_F(KnnQueryTest, multiValuedKExceedsDistinctDocs) {
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0.99f, 0, 0}, {0.98f, 0, 0}}));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{0.5f, 0, 0}}));
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{0.4f, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{0.3f, 0, 0}}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 10);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 4);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 4u);
  EXPECT_EQ(ids[0], "a");
  EXPECT_EQ(ids[1], "b");
  EXPECT_EQ(ids[2], "c");
  EXPECT_EQ(ids[3], "d");

  req->done();
}

TEST_F(KnnQueryTest, multiValuedFillsAfterDeletingTopDoc) {
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0.99f, 0, 0}, {0.98f, 0, 0}}));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{0.5f, 0, 0}}));
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{0.4f, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{0.3f, 0, 0}}));
  h.commit({"*"});

  std::vector<std::string> del{"a"};
  h.deleteByIds(del, UpdateMessage::COMMIT);

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 3);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 3);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "b");
  EXPECT_EQ(ids[1], "c");
  EXPECT_EQ(ids[2], "d");

  req->done();
}

TEST_F(KnnQueryTest, flatMultiValuedIgnoresCandidateCap) {
  MaxKnnCandidatesGuard guard(3);
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0.99f, 0, 0}, {0.98f, 0, 0}}));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{0.5f, 0, 0}}));
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{0.4f, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{0.3f, 0, 0}}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 4);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 4);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 4u);
  EXPECT_EQ(ids[0], "a");
  EXPECT_EQ(ids[1], "b");
  EXPECT_EQ(ids[2], "c");
  EXPECT_EQ(ids[3], "d");

  req->done();
}

// Multi-valued across multiple segments: each segment resolves its own value
// ranks via its own valueRank->docId map, combined with the per-segment FAISS-id
// prefix, and hits are grouped across segments.  A no-vector doc in each segment
// makes identity resolution land on the wrong doc, so correct ids prove the
// per-segment maps are applied (not valueRank-as-docId).
TEST_F(KnnQueryTest, multiValuedMultiSegment) {
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  // Segment 0 (docRanks): s0_a[0] 2 vecs, s0_g[1] none, s0_b[2] 1 vec.
  h.index(flatdoc("id", std::string("s0_a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0, 1, 0}}));
  h.index(flatdoc("id", std::string("s0_g")));
  h.index(flatdoc("id", std::string("s0_b"), "emb_vs",
                  std::vector<std::vector<float>>{{0.8f, 0, 0}}));
  h.commit();

  // Segment 1 (docRanks): s1_g[0] none, s1_a[1] 1 vec, s1_b[2] 2 vecs.
  // s1_a's only vector is value rank 0 in seg1 -> must resolve to docId 1, not 0.
  h.index(flatdoc("id", std::string("s1_g")));
  h.index(flatdoc("id", std::string("s1_a"), "emb_vs",
                  std::vector<std::vector<float>>{{0.9f, 0, 0}}));
  h.index(flatdoc("id", std::string("s1_b"), "emb_vs",
                  std::vector<std::vector<float>>{{0, 0, 1}, {0, 0, 0.9f}}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 3);
  req->execute();
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 3u);
  // closest chunks: s0_a{1,0,0}=0, s1_a{0.9,0,0}=.01, s0_b{0.8,0,0}=.04
  EXPECT_EQ(ids[0], "s0_a");
  EXPECT_EQ(ids[1], "s1_a");
  EXPECT_EQ(ids[2], "s0_b");
  std::set<std::string> got(ids.begin(), ids.end());
  EXPECT_FALSE(got.count("s0_g")) << "no-vector doc must not appear";
  EXPECT_FALSE(got.count("s1_g")) << "no-vector doc must not appear";
  req->done();
}

// A multi field reads like a single-valued one in every segment where no
// document holds several vectors, and only there.
TEST_F(KnnQueryTest, multiFieldWithOneVectorPerDocReadsAsSingleValued) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::tuning.selector);
  KnnQuery::tuning.selector = KnnPlanner::Selector::FOLD;
  struct Result { std::vector<std::string> ids; std::vector<float> scores; int64_t folded; };
  // several: one more segment, in which one document has two vectors.
  auto run = [&](bool multi, bool sparse, bool deletes, bool several) {
    CollectionHelper h("main");
    h.clear();
    h.getIndexWriter()->setAutomaticMerges(false);
    if (multi) installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(8, 2, 2), 4);
    else installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(8, 2, 2), 4);
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss;
    std::vector<Doc> docs;
    for (int i = 0; i < 512; i++) {
      auto doc = flatdoc("id", std::to_string(i), "keep_s", i % 3 ? "yes" : "no");
      std::vector<float> v{gauss(rng), gauss(rng), gauss(rng), gauss(rng)};
      bool hasVector = !sparse || i % 5 != 0;
      if (hasVector && multi) doc.emplace_back("emb_vs", std::vector<std::vector<float>>{v});
      else if (hasVector) doc.emplace_back("emb_v", v);
      docs.push_back(std::move(doc));
    }
    h.indexAll(docs, UpdateMessage::COMMIT);
    if (several) {
      docs.clear();
      for (int i = 0; i < 512; i++) docs.push_back(flatdoc("id", "m" + std::to_string(i),
          "keep_s", i % 3 ? "yes" : "no", "emb_vs", std::vector<std::vector<float>>(i == 0 ? 2 : 1,
              std::vector<float>{100.0f + (float)i, 0, 0, 0})));
      h.indexAll(docs, UpdateMessage::COMMIT);
    }
    h.commit({"*"});
    if (deletes) h.deleteByIds({"1", "2", "4", "100"}, UpdateMessage::COMMIT);
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs();
    configKnn(cur, multi ? "emb_vs" : "emb_v", {0, 0, 0, 0}, 10, 0, 50, false, 0);
    addMatchFilter(cur, "keep_s", "yes");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    KnnQuery::statsForTests = nullptr;
    return Result{resultIds(*req), resultScores(*req), (int64_t)stats.work.foldDocs};
  };
  for (bool sparse : {false, true}) for (bool deletes : {false, true}) {
    SCOPED_TRACE(std::format("sparse={} deletes={}", sparse, deletes));
    auto single = run(false, sparse, deletes, false), multi = run(true, sparse, deletes, false);
    ASSERT_EQ(10u, single.ids.size());
    EXPECT_EQ(single.ids, multi.ids);
    EXPECT_EQ(single.scores, multi.scores);
    EXPECT_EQ(single.folded, multi.folded);
    if (!sparse) { EXPECT_EQ(0, multi.folded); }
    auto mixed = run(true, sparse, deletes, true);
    ASSERT_EQ(10u, mixed.ids.size());
    for (const auto& id : mixed.ids) EXPECT_NE('m', id[0]);
    EXPECT_GT(mixed.folded, multi.folded);
  }
}

// kNN still works after a segment merge: mergeStrCol must have regenerated the
// valueRank->docId map against the merged (remapped) doc ids, and the rebuilt
// FAISS aux + query resolve hits to the correct merged docs.
TEST_F(KnnQueryTest, multiValuedSurvivesMerge) {
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  // Segment 0: a (2 vecs), b (1 vec).
  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0, 1, 0}}));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{0.8f, 0, 0}}));
  h.commit();

  // Segment 1: c (1 vec), d (2 vecs).
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{0.9f, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{0, 0, 1}, {0, 0, 0.5f}}));
  h.commit();

  // Force-merge, then rebuild the FAISS aux over the merged segment.  Merged
  // docRanks: a=0, b=1, c=2, d=3; value ranks 0,1->a, 2->b, 3->c, 4,5->d.
  // (Identity would mis-map value rank 2->doc 2 (c) and 3->doc 3 (d).)
  h.getIndexWriter()->mergeSegments();
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 3);
  req->execute();
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "a");  // {1,0,0} exact
  EXPECT_EQ(ids[1], "c");  // {0.9,0,0}
  EXPECT_EQ(ids[2], "b");  // {0.8,0,0}
  req->done();
}

// A no-vector doc makes the column sparse, so a vector rank can differ from
// the doc ID whose liveness determines eligibility.
TEST_F(KnnQueryTest, filtersDeletedDocs) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  // Layout (docRank -> id, vector):
  //   0 -> a [1, 0, 0]
  //   1 -> g (no vector)
  //   2 -> b [0.9, 0.1, 0]
  //   3 -> c [0, 1, 0]
  //   4 -> d [0, 0, 1]
  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{1, 0, 0}));
  h.index(flatdoc("id", std::string("g")));
  h.index(flatdoc("id", std::string("b"), "embedding_v", std::vector<float>{0.9f, 0.1f, 0}));
  h.index(flatdoc("id", std::string("c"), "embedding_v", std::vector<float>{0, 1, 0}));
  h.index(flatdoc("id", std::string("d"), "embedding_v", std::vector<float>{0, 0, 1}));
  h.commit({"*"});

  // Delete "b" specifically - at docRank 2 (different from valueRank 1).
  std::vector<std::string> ids{"b"};
  h.deleteByIds(ids, UpdateMessage::COMMIT);

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {1, 0, 0}, 2);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 2);
  auto resIds = resultIds(*req);
  ASSERT_EQ(resIds.size(), 2u);
  for (const auto& id : resIds) {
    EXPECT_NE(id, "b") << "deleted doc should not appear in results";
    EXPECT_NE(id, "g") << "no-vector doc should not appear in vector results";
  }
  // Top hit is "a" (exact match); second is "c" (next-closest live).
  EXPECT_EQ(resIds[0], "a");
  EXPECT_EQ(resIds[1], "c");

  req->done();
}

TEST_F(KnnQueryTest, topDocsFilterConstrainsKnnSearch) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("blue_a"), "color_s", "blue",
                  "embedding_v", std::vector<float>{1.0f, 0.0f}));
  h.index(flatdoc("id", std::string("blue_b"), "color_s", "blue",
                  "embedding_v", std::vector<float>{0.99f, 0.0f}));
  h.index(flatdoc("id", std::string("red_a"), "color_s", "red",
                  "embedding_v", std::vector<float>{0.8f, 0.0f}));
  h.index(flatdoc("id", std::string("red_b"), "color_s", "red",
                  "embedding_v", std::vector<float>{0.7f, 0.0f}));
  h.commit({"*"});

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  configKnn(cur, "embedding_v", {1.0f, 0.0f}, 2);
  addMatchFilter(cur, "color_s", "red");

  req->execute();

  EXPECT_EQ(req->getMatchCount(), 2);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_EQ(ids[0], "red_a");
  EXPECT_EQ(ids[1], "red_b");

  req->done();
}

TEST_F(KnnQueryTest, booleanOptionalKnnsCanFacet) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "group_s", "left",
                  "title_v", std::vector<float>{1.0f, 0.0f},
                  "body_v", std::vector<float>{0.2f, 0.0f}));
  h.index(flatdoc("id", std::string("b"), "group_s", "right",
                  "title_v", std::vector<float>{0.0f, 0.2f},
                  "body_v", std::vector<float>{0.0f, 1.0f}));
  h.index(flatdoc("id", std::string("c"), "group_s", "other",
                  "title_v", std::vector<float>{0.3f, 0.3f},
                  "body_v", std::vector<float>{0.3f, 0.3f}));
  h.commit({"*"});

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.limit(10).countLimit().fields({"id"});
  cur.rawQuery() = qb::boolean(cur.mr(), /*required=*/{},
      /*optional=*/{qb::knn(cur.mr(), "title_v", {1.0f, 0.0f}, 1),
                    qb::knn(cur.mr(), "body_v", {0.0f, 1.0f}, 1)});

  cur.facet("groups", "group_s").limit(-1);

  req->execute();

  EXPECT_EQ(req->getMatchCount(), 2);
  auto ids = resultIds(*req);
  std::set<std::string> got(ids.begin(), ids.end());
  EXPECT_TRUE(got.count("a"));
  EXPECT_TRUE(got.count("b"));
  EXPECT_FALSE(got.count("c"));

  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr);
  ASSERT_TRUE(docs->ops.contains("groups"));
  const auto* facetResult = (*docs->ops.at("groups")).facetResult();
  ASSERT_NE(facetResult, nullptr);
  const auto& facetBids = std::get<api::ColStr>(facetResult->bucket_ids->kind);
  std::map<std::string, int64_t> counts;
  for (size_t i = 0; i < facetResult->counts.size(); i++) {
    counts[std::string(facetBids.v[i])] = facetResult->counts[i];
  }
  ASSERT_EQ(counts.size(), 2u);
  EXPECT_EQ(counts["left"], 1);
  EXPECT_EQ(counts["right"], 1);

  req->done();
}

TEST_F(KnnQueryTest, booleanKnnFilterConstrainsRequiredKnn) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"),
                  "title_v", std::vector<float>{1.0f, 0.0f},
                  "body_v", std::vector<float>{1.0f, 0.0f}));
  h.index(flatdoc("id", std::string("b"),
                  "title_v", std::vector<float>{0.8f, 0.0f},
                  "body_v", std::vector<float>{0.0f, 1.0f}));
  h.index(flatdoc("id", std::string("c"),
                  "title_v", std::vector<float>{0.0f, 1.0f},
                  "body_v", std::vector<float>{0.5f, 0.5f}));
  h.commit({"*"});

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.limit(10).countLimit().fields({"id"});
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{qb::knn(cur.mr(), "title_v", {1.0f, 0.0f}, 1)},
      /*optional=*/{}, /*prohibited=*/{},
      /*filter=*/{qb::knn(cur.mr(), "body_v", {0.0f, 1.0f}, 1)});

  req->execute();

  EXPECT_EQ(req->getMatchCount(), 1);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], "b");

  req->done();
}

TEST_F(KnnQueryTest, booleanTermRequiredUsesKnnFilter) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "foo_w", "apple",
                  "body_v", std::vector<float>{1.0f, 0.0f}));
  h.index(flatdoc("id", std::string("b"), "foo_w", "apple",
                  "body_v", std::vector<float>{0.0f, 1.0f}));
  h.index(flatdoc("id", std::string("c"), "foo_w", "orange",
                  "body_v", std::vector<float>{0.0f, 0.9f}));
  h.commit({"*"});

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.limit(10).countLimit().fields({"id"});
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{qb::match(cur.mr(), "foo_w", "apple")},
      /*optional=*/{}, /*prohibited=*/{},
      /*filter=*/{qb::knn(cur.mr(), "body_v", {0.0f, 1.0f}, 1)});

  req->execute();

  EXPECT_EQ(req->getMatchCount(), 1);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], "b");

  req->done();
}

TEST_F(KnnQueryTest, booleanDisjointRequiredAndKnnFilterReturnsEmpty) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "foo_w", "apple",
                  "body_v", std::vector<float>{1.0f, 0.0f}));
  h.index(flatdoc("id", std::string("b"), "foo_w", "orange",
                  "body_v", std::vector<float>{0.0f, 1.0f}));
  h.commit({"*"});

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.limit(10).countLimit().fields({"id"});
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{qb::match(cur.mr(), "foo_w", "apple")},
      /*optional=*/{}, /*prohibited=*/{},
      /*filter=*/{qb::knn(cur.mr(), "body_v", {0.0f, 1.0f}, 1)});

  req->execute();

  EXPECT_EQ(req->getMatchCount(), 0);
  EXPECT_TRUE(resultIds(*req).empty());

  req->done();
}

TEST_F(KnnQueryTest, booleanFilterOnlyAppliesProhibited) {
  CollectionHelper h("main");

  h.index(flatdoc("id", std::string("a"), "foo_w", "apple", "state_s", "ok"));
  h.index(flatdoc("id", std::string("b"), "foo_w", "apple", "state_s", "blocked"));
  h.index(flatdoc("id", std::string("c"), "foo_w", "orange", "state_s", "ok"));
  h.commit();

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.limit(10).withStats().fields({"id"});
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{}, /*optional=*/{},
      /*prohibited=*/{qb::match(cur.mr(), "state_s", "blocked")},
      /*filter=*/{qb::match(cur.mr(), "foo_w", "apple")});

  req->execute();

  EXPECT_EQ(req->getMatchCount(), 1);
  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 1u);
  ASSERT_EQ(scores.size(), 1u);
  EXPECT_EQ(ids[0], "a");
  EXPECT_EQ(scores[0], 0.0f);

  req->done();
}

// must_not is a pre-filter for kNN like filter is: excluding the nearest
// neighbors must still return k hits, for a required or optional kNN, with or
// without filters and deletes, and through a nested boolean.
TEST_F(KnnQueryTest, booleanProhibitedConstrainsKnnDomain) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  for (int i = 0; i < 12; i++) {
    h.index(flatdoc("id", std::format("d{}", i),
                    "state_s", i < 5 ? "blocked" : "ok",
                    "foo_w", i == 6 ? "orange" : "apple",
                    "body_v", std::vector<float>{(float)i, 0.0f}));
  }
  h.commit({"*"});

  auto run = [&](bool optional, bool filtered, bool nested, int wrapper = 0) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.limit(10).countLimit().fields({"id"});
    auto& mr = cur.mr();
    std::vector<api::Query> knn{qb::knn(mr, "body_v", {0.0f, 0.0f}, 3)};
    if (wrapper == 1) {
      knn[0] = qb::constantScore(mr, knn[0]);
    } else if (wrapper == 2) {
      knn[0] = qb::rescore(mr, knn[0], "add(score,1)");
      std::get<api::RescoreQuery>(knn[0].kind).min_score = 0.0f;
    } else if (wrapper == 3) {
      // Keep a scored optional alongside the kNN so this inner boolean
      // cannot collapse to its sole mandatory child.
      std::array<api::Query, 1> scoring{qb::match(mr, "foo_w", "apple")};
      knn[0] = qb::boolean(mr, knn, scoring);
    } else if (wrapper == 4) {
      // A kNN filter clause of an inner boolean still selects inside the
      // domain the outer boolean hands down.
      std::vector<api::Query> noClauses, scoring{qb::match(mr, "foo_w", "apple")};
      knn[0] = qb::boolean(mr, noClauses, scoring, noClauses, knn);
    }
    std::vector<api::Query> blocked{qb::match(mr, "state_s", "blocked")};
    std::vector<api::Query> none, filter;
    if (filtered) filter.push_back(qb::match(mr, "foo_w", "apple"));
    std::vector<api::Query> q{optional
        ? qb::boolean(mr, none, knn, blocked, filter)
        : qb::boolean(mr, knn, none, blocked, filter)};
    cur.rawQuery() = nested ? qb::boolean(mr, std::span<const api::Query>(q)) : q[0];
    req->execute();
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->errorMsg();
    auto ids = resultIds(*req);
    std::sort(ids.begin(), ids.end());
    req->done();
    return ids;
  };
  using Ids = std::vector<std::string>;
  for (bool optional : {false, true}) {
    for (bool nested : {false, true}) {
      EXPECT_EQ(run(optional, false, nested), (Ids{"d5", "d6", "d7"}));
      // Beside a filter an optional clause only scores (min_match 0).
      EXPECT_EQ(run(optional, true, nested), optional
          ? (Ids{"d10", "d11", "d5", "d7", "d8", "d9"}) : (Ids{"d5", "d7", "d8"}));
    }
  }

  for (int wrapper : {1, 2, 3, 4}) {
    for (bool optional : {false, true}) {
      EXPECT_EQ(run(optional, false, false, wrapper), (Ids{"d5", "d6", "d7"}));
    }
  }

  h.deleteById("d5", UpdateMessage::COMMIT);
  for (int wrapper : {0, 1, 2, 3}) {
    EXPECT_EQ(run(false, false, false, wrapper), (Ids{"d6", "d7", "d8"}));
    EXPECT_EQ(run(false, true, false, wrapper), (Ids{"d7", "d8", "d9"}));
  }
}

// A prohibited clause that matches everything leaves the kNN no domain: 0
// hits, not a hang or the unfiltered top-k. One that matches nothing changes
// nothing.
TEST_F(KnnQueryTest, booleanProhibitedMatchAllOrNothingWithKnn) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  for (int i = 0; i < 6; i++) {
    h.index(flatdoc("id", std::format("d{}", i), "state_s", "ok",
                    "body_v", std::vector<float>{(float)i, 0.0f}));
  }
  h.commit({"*"});

  auto run = [&](bool optional, bool matchAll) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.limit(10).countLimit().fields({"id"});
    auto& mr = cur.mr();
    std::vector<api::Query> knn{qb::knn(mr, "body_v", {0.0f, 0.0f}, 3)};
    std::vector<api::Query> none;
    std::vector<api::Query> prohibited{matchAll
        ? qb::all()
        : qb::match(mr, "state_s", "blocked")};
    cur.rawQuery() = optional
        ? qb::boolean(mr, none, knn, prohibited, none)
        : qb::boolean(mr, knn, none, prohibited, none);
    req->execute();
    EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->errorMsg();
    auto ids = resultIds(*req);
    std::sort(ids.begin(), ids.end());
    req->done();
    return ids;
  };
  using Ids = std::vector<std::string>;
  for (bool optional : {false, true}) {
    EXPECT_TRUE(run(optional, true).empty());
    EXPECT_EQ(run(optional, false), (Ids{"d0", "d1", "d2"}));
  }
}

TEST_F(KnnQueryTest, logicalDomainConsumption) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", "a", "foo_w", "apple",
                  "body_v", std::vector<float>{1, 0}), UpdateMessage::COMMIT);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr("body_v");
  std::vector<float> vector{1, 0};
  KnnQuery knn("body_v", type, vector, 1);
  TermQuery term("foo_w", "apple");
  google::protobuf::Arena arena;
  auto* program = ValueExprParser({reader->schema().get(), {}}, arena).parse("score");
  Query* children[]{&term, &knn};
  for (Query* child : children) {
    bool expected = child == &knn;
    BoostQuery boost(child, 2);
    ConstantScoreQuery constant(child);
    ForcePrepareQuery force(child);
    MinScoreQuery minimum(child, 0);
    RescoreQuery rescore(child, program);
    Query* disjuncts[]{&term, child};
    MemPool queryPool;
    auto* dismax = DisMaxQuery::make(queryPool, disjuncts, 0.5f);
    Query* wrappers[]{child, &boost, &constant, &force, &minimum, &rescore, dismax};
    for (Query* query : wrappers) {
      EXPECT_EQ(expected, logicalConsumesDomain(*query));
      for (int flags : {0, Query::NEED_SCORES}) {
        MemPool pool;
        Query::Context context(pool, *reader);
        EXPECT_EQ(expected, query->createWeight(context, flags)->consumesDomain());
      }
    }
  }
  std::array<Query*, 1> consumer{&knn};
  for (int role = 0; role < 4; role++) {
    std::array<std::span<Query*>, 4> clauses{};
    clauses[role] = consumer;
    BooleanQuery boolean(clauses[0], clauses[1], clauses[2], clauses[3]);
    EXPECT_TRUE(logicalConsumesDomain(boolean));
  }
  Query* required[]{&term};
  BooleanQuery predicate(required, {}, {}, {});
  EXPECT_FALSE(logicalConsumesDomain(predicate));
  BooleanQuery mandOpt(required, consumer, {}, {});
  EXPECT_TRUE(logicalConsumesDomain(mandOpt));
  MemPool pool;
  Query::Context context(pool, *reader);
  EXPECT_FALSE(mandOpt.createWeight(context, 0)->consumesDomain());
}

class KnnBooleanDomainTest : public KnnQueryTest {
protected:
  CollectionHelper helper;
  std::shared_ptr<FilterCache> cache;

  struct Clauses {
    std::pmr::memory_resource& mr;
    api::Query near = qb::knn(mr, "body_v", {0, 0}, 2, 0, true);
    api::Query far = qb::knn(mr, "body_v", {3, 0}, 2, 0, true);
    api::Query range = qb::range(mr, "rank_i", qb::valI64(mr, 2), nullptr, nullptr, nullptr);
    api::Query blocked = qb::match(mr, "cat_s", "y");
    api::Query term = qb::match(mr, "all_s", "t");
    api::Query rank = qb::match(mr, "id", "2");
  };
  using MakeQuery = std::function<api::Query(Clauses&)>;
  enum class Caller { SCORED, COUNT, FIELD_SORT, CONSTANT_SCORE, RESCORE, FACET };
  struct Result {
    int64_t count;
    std::vector<std::string> ids;
    std::map<std::string, float> scores;
    std::vector<std::string> warnings;
  };

  void SetUp() override {
    KnnQueryTest::SetUp();
    installVecSchema(helper.collection(), api::VectorMetric::L2);
    FilterCacheConfig config;
    config.maxBytes = 4 * 1024 * 1024;
    config.minSegmentDocs = 0;
    config.admissionThreshold = 1;
    cache = std::make_shared<FilterCache>(config);
    helper.getIndexWriter()->snapshots.readers.filterCache = cache;
    for (int i = 0; i < 4; i++) {
      helper.index(flatdoc("id", std::to_string(i), "rank_i", (int64_t)i,
          "cat_s", i < 2 ? "y" : "x", "all_s", "t",
          "body_v", std::vector<float>{(float)i, 0}));
    }
    helper.commit({"*"});
  }

  Result run(const MakeQuery& make, Caller caller = Caller::SCORED) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->topDocs("q").countLimit().limit(caller == Caller::COUNT ? 0 : 10)
                   .fields({"id"});
    auto& mr = cur.mr();
    Clauses clauses{mr};
    auto q = make(clauses);
    if (caller == Caller::SCORED) cur.getScores();
    if (caller == Caller::FIELD_SORT) qb::sort(cur, "rank_i", qb::ASC);
    if (caller == Caller::CONSTANT_SCORE) q = qb::constantScore(mr, q);
    if (caller == Caller::RESCORE) q = qb::rescore(mr, q, "1");
    cur.rawQuery() = q;
    if (caller == Caller::FACET) {
      cur.allQuery();
      auto& facet = cur.facet("f", "cat_s").rawOp().kind.emplace<api::QueryFacet>();
      auto* bucket = build::allocArray(facet.buckets, 1, mr);
      bucket->name = "selected";
      auto* stored = build::allocMessage<api::Query>(mr);
      *stored = q;
      bucket->query = stored;
    }
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    Result result{req->getMatchCount("q"), resultIds(*req), {}, {}};
    for (const auto& warning : req->responses.back()->proto.warnings) {
      result.warnings.emplace_back(warning.code);
    }
    if (caller == Caller::FACET) {
      result.count = req->docList("q")->ops.at("f")->facetResult()->counts[0];
      result.ids.clear();
    }
    auto scores = resultScores(*req);
    for (size_t i = 0; i < scores.size(); i++) result.scores[result.ids[i]] = scores[i];
    std::sort(result.ids.begin(), result.ids.end());
    return result;
  }
};

TEST_F(KnnBooleanDomainTest, inheritedDomainFilterSelectsInsideParentMatches) {
  cache->resize(0);
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":"rank_i:>=2","ops":{"child":{
    "domain":{"filter":[{"knn":{"field":"body_v","query":[0,0],"k":1,"exact":true}}]},
    "top_docs":{"fields":["id"],"count_limit":-1}}}})", req->rawRequest(), req->mr);
  req->execute(false);
  ASSERT_OK(req);
  const auto* child = req->docList()->ops.at("child")->docList();
  ASSERT_EQ(1, *child->found);
  EXPECT_EQ("2", std::get<api::ColStr>(child->columns.find("id")->kind).v[0]);
}

namespace {
std::string exactDomainKnn(int target, int k = 1) {
  return std::format(R"({{"knn":{{"field":"body_v","query":[{},0],"k":{},"exact":true}}}})", target, k);
}

const auto nearestDomainFilter = exactDomainKnn(0);

std::string inheritedDomainChild(std::string_view filters) {
  return R"({"domain":{"filter":[)" + std::string(filters)
      + R"(]},"top_docs":{"fields":["id"],"count_limit":-1}})";
}

void expectDomainIds(const api::DocList& child, std::initializer_list<std::string_view> expected) {
  ASSERT_TRUE(child.found.has_value());
  ASSERT_EQ(expected.size(), *child.found);
  if (expected.size() == 0) return;
  auto ids = std::get<api::ColStr>(child.columns.at("id").kind).v;
  std::vector<std::string_view> actual(ids.begin(), ids.end());
  std::ranges::sort(actual);
  EXPECT_EQ(std::vector<std::string_view>(expected), actual);
}
} // namespace

TEST_F(KnnBooleanDomainTest, inheritedDomainFiltersUseRoutedBases) {
  auto near = inheritedDomainChild(nearestDomainFilter);
  ASSERT_TRUE(helper.index(flatdoc("id", "4", "rank_i", (int64_t)4,
      "body_v", std::vector<float>{4, 0}), UpdateMessage::COMMIT).success);
  for (bool deletes : {false, true}) {
    if (deletes) {
      ASSERT_TRUE(helper.deleteByIds({"2"}, UpdateMessage::COMMIT).success);
    }
    // Warm the reader-stable value for this exact filter before using it
    // under two different routed bases. Plain extras must stay independent.
    auto hits = cache->counters().readerStableHits;
    for (int repeat = 0; repeat < 2; repeat++) {
      auto warm = localReq(helper.getSearchEngine());
      parseQueryRequest(R"({"ops":{"warm":)" + near + "}}", warm->rawRequest(), warm->mr);
      warm->execute(1);
      ASSERT_OK(warm);
      expectDomainIds(*warm->docList("warm"), {"0"});
    }
    EXPECT_GT(cache->counters().readerStableHits, hits);
    hits = cache->counters().readerStableHits;
    auto prepares = KnnQuery::prepareCallsForTests.load();
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"({"query":"rank_i:>=2","filter":[{"query":"rank_i:>=4","except_ops":["wide","plain","paired"]},
        {"query":"*:*","except_ops":["wide"]}],
        "ops":{"wide":)" + near + R"(,"narrow":)" + near + R"(,"plain":)"
        + inheritedDomainChild(nearestDomainFilter + R"(,"rank_i:>=4")") + R"(,"paired":)"
        + inheritedDomainChild(nearestDomainFilter + "," + exactDomainKnn(4)) + "}}",
        req->rawRequest(), req->mr);
    req->execute(1);
    ASSERT_OK(req);
    auto& ops = req->docList()->ops;
    expectDomainIds(*ops.at("wide")->docList(), {deletes ? "3" : "2"});
    expectDomainIds(*ops.at("narrow")->docList(), {"4"});
    expectDomainIds(*ops.at("plain")->docList(), {});
    expectDomainIds(*ops.at("paired")->docList(), {});
    EXPECT_EQ(prepares + 3, KnnQuery::prepareCallsForTests.load());
    EXPECT_EQ(hits, cache->counters().readerStableHits);
  }
}

TEST_F(KnnBooleanDomainTest, inheritedDomainFilterUsesPreparedParentKnnMatches) {
  for (int limit : {10, 0}) {
    SCOPED_TRACE(limit);
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"({"query":)" + exactDomainKnn(0, 3) + R"(,"limit":)" + std::to_string(limit)
        + R"(,"ops":{"child":)" + inheritedDomainChild(exactDomainKnn(3)) + "}}", req->rawRequest(), req->mr);
    req->execute(1);
    ASSERT_OK(req);
    expectDomainIds(*req->docList()->ops.at("child")->docList(), {"2"});
  }
}

TEST_F(KnnBooleanDomainTest, inheritedDomainFilterUsesFilteredTermMatches) {
  cache->resize(0);
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"boolean":{"required":["all_s:t"],"filter":[)" + exactDomainKnn(3, 2)
      + R"(]}},"get_scores":true,"count_limit":-1,"ops":{"child":)" + inheritedDomainChild(exactDomainKnn(0)) + "}}",
      req->rawRequest(), req->mr);
  req->execute(1);
  ASSERT_OK(req);
  EXPECT_EQ(2, req->docList()->found);
  expectDomainIds(*req->docList()->ops.at("child")->docList(), {"2"});
}

TEST_F(KnnBooleanDomainTest, inheritedDomainFilterSelectsGloballyAcrossSegments) {
  ASSERT_TRUE(helper.index(flatdoc("id", "5", "rank_i", (int64_t)5, "cat_s", "x",
      "body_v", std::vector<float>{0.5f, 0}), UpdateMessage::COMMIT).success);
  ASSERT_EQ(2u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  for (bool all : {false, true}) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"({"query":)" + std::string(all ? R"("*:*")" : R"("rank_i:>=2")")
        + R"(,"ops":{"child":)" + inheritedDomainChild(exactDomainKnn(0, 2)) + "}}", req->rawRequest(), req->mr);
    req->execute(1);
    ASSERT_OK(req);
    expectDomainIds(*req->docList()->ops.at("child")->docList(), {all ? "0" : "2", "5"});
  }
}

TEST_F(KnnBooleanDomainTest, inheritedDomainFilterUsesKnnFilteredParentDomain) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":"*:*","ops":{"c":{"domain":{"filter":[)" + exactDomainKnn(3, 3)
      + R"(]},"top_docs":{"fields":["id"],"count_limit":-1,"ops":{"g":)"
      + inheritedDomainChild(nearestDomainFilter) + "}}}}}", req->rawRequest(), req->mr);
  req->execute(1);
  ASSERT_OK(req);
  auto& child = *req->docList()->ops.at("c")->docList();
  expectDomainIds(child, {"1", "2", "3"});
  expectDomainIds(*child.ops.at("g")->docList(), {"1"});
}

TEST_F(KnnBooleanDomainTest, inheritedDomainFiltersUseBucketAndGroupMatches) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":"*:*","ops":{"bucket":{"query_facet":{"buckets":{"x":"cat_s:x"},
      "ops":{"child":)"
      + inheritedDomainChild(nearestDomainFilter) + "}}}}}", req->rawRequest(), req->mr);
  req->execute(1);
  ASSERT_OK(req);
  auto& bucket = *req->docList()->ops.at("bucket")->facetResult();
  const auto& child = std::get<api::ArrVal>(bucket.ops.at("child")->kind).v[0];
  expectDomainIds(*child.docList(), {"2"});

  auto grouped = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":"*:*","sort":"rank_i asc","collapse":{"field":"cat_s","ops":{"child":)"
      + inheritedDomainChild(exactDomainKnn(3)) + "}}}", grouped->rawRequest(), grouped->mr);
  grouped->execute(1);
  ASSERT_OK(grouped);
  auto& groups = std::get<api::ArrVal>(grouped->docList()->groups->ops.at("child")->kind).v;
  ASSERT_EQ(2u, groups.size());
  expectDomainIds(*groups[0].docList(), {"1"});
  expectDomainIds(*groups[1].docList(), {"3"});
}

TEST_F(KnnBooleanDomainTest, resetDomainQueryReservesBeforeKnnPreparation) {
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  // Root production needs four set allowances, and the reset needs two more.
  forcedRequestMemoryMaxBytes = 5 * DomainVariantPlan().estimatedSetBytes(reader->segments().front().maxDoc());
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"ops":{"child":{"domain":{"query":)" + nearestDomainFilter
      + R"(},"top_docs":{"limit":0,"count_limit":-1}}}})", req->rawRequest(), req->mr);
  auto prepares = KnnQuery::prepareCallsForTests.load();
  req->execute(1);
  EXPECT_NE(std::string::npos, req->errorMsg().find("root domain source segment 0")) << req->errorMsg();
  EXPECT_EQ(prepares, KnnQuery::prepareCallsForTests.load());
}

TEST_F(KnnBooleanDomainTest, resetDomainFiltersUseRoutedBaseBeforeQuery) {
  auto prepares = KnnQuery::prepareCallsForTests.load();
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":"id:2","filter":["rank_i:>=3"],"ops":{"child":{
    "domain":{"query":)" + nearestDomainFilter + R"(,"apply_parent_filters":true,
    "filter":[)" + nearestDomainFilter + R"(]},"top_docs":{"fields":["id"],"count_limit":-1}}}})",
    req->rawRequest(), req->mr);
  req->execute(1);
  ASSERT_OK(req);
  expectDomainIds(*req->docList()->ops.at("child")->docList(), {"3"});
  EXPECT_EQ(prepares + 1, KnnQuery::prepareCallsForTests.load());
}

TEST_F(KnnBooleanDomainTest, resetDomainFilterSelectsIndependentlyOfResetQuery) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":"id:3","ops":{"child":{
    "domain":{"query":"rank_i:>=2","filter":[)" + nearestDomainFilter
    + R"(]},"top_docs":{"fields":["id"],"count_limit":-1}}}})", req->rawRequest(), req->mr);
  req->execute(1);
  ASSERT_OK(req);
  expectDomainIds(*req->docList()->ops.at("child")->docList(), {});
}

TEST_F(KnnBooleanDomainTest, bucketResetDomainFiltersUseParentFilters) {
  std::string child = R"("child":{"domain":{"query":"*:*","apply_parent_filters":true,"filter":[)"
      + nearestDomainFilter
      + R"(]},"top_docs":{"fields":["id"],"count_limit":-1}})";
  for (auto body : {
      R"({"filter":["rank_i:>=3"],"ops":{"bucket":{"query_facet":{"buckets":{"x":"cat_s:x"},"ops":{)"
          + child + "}}}}}",
      R"({"filter":["rank_i:>=3"],"collapse":{"field":"cat_s","ops":{)" + child + "}}}",
      R"({"ops":{"q":{"fusion":{"rrf":{},"filter":["rank_i:>=3"],
        "sources":{"s":{"limit":4}},"collapse":{"field":"cat_s","ops":{)" + child + "}}}}}}"}) {
    SCOPED_TRACE(body);
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(body, req->rawRequest(), req->mr);
    req->execute(1);
    ASSERT_OK(req);
    auto& list = *req->docList();
    const auto& ops = list.groups ? list.groups->ops : list.ops.at("bucket")->facetResult()->ops;
    expectDomainIds(*std::get<api::ArrVal>(ops.at("child")->kind).v[0].docList(), {"3"});
  }
}

TEST_F(KnnBooleanDomainTest, structuralTopDocsInheritAndResetExtraDomains) {
  auto req = localReq(helper.getSearchEngine());
  std::string near = std::string(R"("filter":[)") + nearestDomainFilter + ']';
  parseQueryRequest(R"({"ops":{"bucket":{"query_facet":{"buckets":{"x":"cat_s:x"},"ops":{
    "list":{"top_docs":{"query":"id:3","filter":["rank_i:>=3"],"ops":{
      "inherit":{"domain":{)" + near + R"(},"top_docs":{"fields":["id"],"count_limit":-1}},
      "reset":{"domain":{"query":"*:*","apply_parent_filters":true,)" + near
      + R"(},"top_docs":{"fields":["id"],"count_limit":-1}}}}}}}}}})", req->rawRequest(), req->mr);
  req->execute(1);
  ASSERT_OK(req);
  auto& bucket = *req->responses.back()->proto.ops.at("bucket")->facetResult();
  auto& ops = std::get<api::ArrVal>(bucket.ops.at("list")->kind).v[0].docList()->ops;
  expectDomainIds(*ops.at("inherit")->docList(), {"3"});
  expectDomainIds(*ops.at("reset")->docList(), {"3"});
}

TEST_F(KnnBooleanDomainTest, pinnedListSharesPreparedFilterWithRanking) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":"all_s:t","sort":"rank_i asc","fields":["id"],"count_limit":-1,
      "filter":[{"knn":{"field":"body_v","query":[0,0],"k":2,"exact":true}}],
      "pins":["1","3"],"explain_pins":true})", req->rawRequest(), req->mr);
  req->execute(1);
  ASSERT_OK(req);
  EXPECT_EQ((std::vector<std::string>{"1", "0"}), resultIds(*req));
  EXPECT_EQ(0, req->docList()->found_pinned);
  auto pins = req->docList()->pins;
  ASSERT_EQ(2u, pins.size());
  EXPECT_EQ(1, pins[0].at);
  EXPECT_EQ(api::PinResult::DropReason::FILTER, pins[1].dropped);
  auto& root = static_cast<RootOp::Calc*>(req->rootCalc.get())->getOp();
  auto& list = static_cast<TopDocsReq&>(*root.subOps.at("q"));
  EXPECT_EQ(1u, list.filterWeights.size());
  EXPECT_TRUE(list.foldedPinFilterWeights.empty());
}

TEST_F(KnnBooleanDomainTest, fullFiltersReuseReaderStableMembership) {
  TopDocsFilterFoldGuard separateFilters(true);
  std::string query = R"({"boolean":{"required":["all_s:t"],
      "filter":[{"knn":{"field":"body_v","query":[0,0],"k":2,"exact":true}}]}})";
  for (bool deletes : {false, true}) {
    if (deletes) { ASSERT_TRUE(helper.deleteByIds({"0"}, UpdateMessage::COMMIT).success); }
    auto expected = deletes ? std::vector<std::string>{"1","2"} : std::vector<std::string>{"0","1"};
    for (const auto& body : {
          R"({"ops":{"q":{"domain":{"filter":["rank_i:>=0"]},"top_docs":{"fields":["id"],"query":)" + query + "}}}}",
          R"({"ops":{"q":{"fusion":{"rrf":{},"fields":["id"],"filter":["rank_i:>=0"],
              "sources":{"v":{"limit":4,"query":)" + query + "}}}}}}",
          R"({"ops":{"q":{"top_docs":{"fields":["id"],"filter":["rank_i:>=0"],"query":)" + query + "}}}}"}) {
      SCOPED_TRACE(::testing::Message() << "deletes=" << deletes << " request=" << body);
      cache->clear();
      for (int i = 0; i < 2; i++) {
        auto before = cache->counters().readerStableHits;
        auto req = localReq(helper.getSearchEngine());
        parseQueryRequest(body, req->rawRequest(), req->mr);
        req->execute(1);
        ASSERT_TRUE(req->ok()) << req->errorMsg();
        auto ids = resultIds(*req);
        std::sort(ids.begin(), ids.end());
        EXPECT_EQ(expected, ids);
        if (i == 1) { EXPECT_GT(cache->counters().readerStableHits, before); }
      }
    }
  }
}

TEST_F(KnnBooleanDomainTest, residentRequiredMembershipDoesNotRestrictSiblingSelection) {
  auto collect = [&](bool explicitScore) {
    auto req = localReq(helper.getSearchEngine());
    auto& top = req->topDocs("q").getScores().countLimit().fields({"id"});
    auto& mr = top.mr();
    auto range = qb::range(mr, "rank_i", qb::valI64(mr, 1), nullptr, nullptr, nullptr);
    top.rawQuery() = qb::boolean(mr, {qb::knn(mr, "body_v", {0, 0}, 2, 0, true),
        explicitScore ? qb::constantScore(mr, range, 3.25f) : range});
    req->execute(1); EXPECT_OK(req);
    return std::pair(resultIds(*req), resultScores(*req));
  };
  cache->resize(0);
  std::array ordinary{collect(false), collect(true)};
  for (const auto& result : ordinary) EXPECT_EQ((std::vector<std::string>{"1"}), result.first);
  ASSERT_EQ(1u, ordinary[0].second.size());
  ASSERT_EQ(1u, ordinary[1].second.size());
  EXPECT_FLOAT_EQ(ordinary[0].second[0] + 3.25f, ordinary[1].second[0]);
  cache->resize(4 * 1024 * 1024);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  MemPool pool;
  Query::Context context(pool, *reader, {}, nullptr,
      FilterKeyContext{.schemaGen = reader->schema()->gen_, .timeZone = {}});
  NumericPredicateQuery range("rank_i", 1, INT64_MAX);
  auto* use = context.getFilterUse(range);
  auto probe = use->probe(0);
  ASSERT_EQ(FilterCache::Probe::Kind::BUILD, probe.kind());
  auto* weight = range.createWeight(context, 0);
  use->publishRaw(0, probe, QueryPrep::materializeRawFilter(
      *weight, nullptr, reader->segments()[0]), 1'000'000);
  for (bool explicitScore : {false, true}) {
    auto hits = cache->counters().hits;
    EXPECT_EQ(ordinary[explicitScore], collect(explicitScore));
    EXPECT_GT(cache->counters().hits, hits);
  }
}

TEST_F(KnnBooleanDomainTest, prohibitedConsumerKeepsItsDomainAcrossCallers) {
  auto make = [](Clauses& c) {
    auto excluded = qb::knn(c.mr, "body_v", {0, 0}, 1, 0, true);
    auto inner = qb::boolean(c.mr, {}, {}, {excluded});
    return qb::boolean(c.mr, {c.term, inner}, {}, {}, {c.range});
  };
  for (auto caller : {Caller::SCORED, Caller::COUNT, Caller::FIELD_SORT,
                      Caller::CONSTANT_SCORE, Caller::RESCORE, Caller::FACET}) {
    cache->clear();
    for (int repeat = 0; repeat < 2; repeat++) {
      SCOPED_TRACE(::testing::Message() << (int)caller << " repeat=" << repeat);
      auto result = run(make, caller);
      EXPECT_EQ(1, result.count);
      if (caller != Caller::COUNT && caller != Caller::FACET) {
        EXPECT_EQ((std::vector<std::string>{"3"}), result.ids);
      }
    }
  }
}

TEST_F(KnnBooleanDomainTest, cachedProhibitedConsumerFoldsIntoFilteredDomain) {
  // The fixture admits on first sight, so the excluded kNN is a reader-stable
  // cache build that the fold then reads inside a filtered (non-canonical) domain.
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->topDocs("q").countLimit().fields({"id"});
  auto& mr = cur.mr();
  auto range = qb::range(mr, "rank_i", qb::valI64(mr, 1), nullptr, nullptr, nullptr);
  cur.rawQuery() = qb::boolean(mr, {qb::knn(mr, "body_v", {0, 0}, 2, 0, true)}, {},
      {qb::knn(mr, "body_v", {1, 0}, 1, 0, true)}, {range});
  req->execute();
  ASSERT_OK(req);
  auto ids = resultIds(*req);
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ((std::vector<std::string>{"2", "3"}), ids);
}

TEST_F(KnnBooleanDomainTest, requiredNegationPreservesOptionalKnnSelection) {
  auto make = [](Clauses& c) {
    auto negative = qb::boolean(c.mr, {}, {}, {c.blocked});
    return qb::boolean(c.mr, {negative}, {qb::knn(c.mr, "body_v", {0, 0}, 1, 0, true)});
  };
  auto result = run(make);
  EXPECT_EQ((std::vector<std::string>{"2", "3"}), result.ids);
  EXPECT_FLOAT_EQ(0, result.scores.at("2"));
  EXPECT_FLOAT_EQ(0, result.scores.at("3"));
}

TEST_F(KnnBooleanDomainTest, filterComplementSelectsOnInput) {
  auto result = run([](Clauses& c) {
    auto nearest = qb::knn(c.mr, "body_v", {0, 0}, 1, 0, true);
    auto negative = qb::boolean(c.mr, {}, {}, {nearest});
    return qb::boolean(c.mr, {}, {nearest}, {}, {negative});
  });
  EXPECT_EQ((std::vector<std::string>{"1", "2", "3"}), result.ids);
}

TEST_F(KnnBooleanDomainTest, optionalConsumerCanStillLift) {
  auto make = [](Clauses& c) {
    auto inner = qb::boolean(c.mr, {c.term}, {qb::knn(c.mr, "body_v", {0, 0}, 1, 0, true)});
    return qb::boolean(c.mr, {inner}, {}, {}, {c.range});
  };
  auto result = run(make);
  EXPECT_EQ((std::vector<std::string>{"2", "3"}), result.ids);
  EXPECT_GT(result.scores.at("2"), result.scores.at("3"));
}

TEST_F(KnnBooleanDomainTest, inliningKeepsEquivalentPrepareStages) {
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr("body_v");
  std::vector<float> vector{0, 0};
  KnnQuery knn("body_v", type, vector, 2);
  TermQuery term("all_s", "t");
  NumericPredicateQuery range("rank_i", 2, 3);
  Query* scalar[]{&term};
  Query* consumer[]{&knn};
  Query* filter[]{&range};
  BooleanQuery requiredKnn(consumer, {}, {}, {}), filterKnn(scalar, {}, {}, consumer),
      prohibitedKnn(scalar, {}, consumer, {}), ranked(scalar, consumer, {}, filter),
      predicate({}, {}, {}, filter);
  BoostQuery requiredChild(&requiredKnn, 2), filterChild(&filterKnn, 2), prohibitedChild(&prohibitedKnn, 2);
  struct Case {
    std::vector<Query*> required, optional, filters;
    bool inlines;
  };
  Case cases[]{
      {{&term, &requiredChild}, {}, {&range}, true},
      {{&term, &filterChild}, {}, {&range}, false},
      {{&term, &prohibitedChild}, {}, {&range}, false},
      {{&term}, {}, {&range, &requiredChild}, false},
      {{&term}, {}, {&range, &filterChild}, true},
      {{&term}, {}, {&range, &prohibitedChild}, true},
      {{&ranked}, {}, {&range}, true},
      {{&predicate, &knn}, {}, {}, false},
      {{&predicate}, {&knn}, {}, false}};
  for (auto& row : cases) {
    SCOPED_TRACE(&row - cases);
    MemPool pool;
    BooleanQuery query(row.required, row.optional, {}, row.filters);
    auto view = query.normalizationForTest(pool);
    EXPECT_EQ(row.inlines, (view.ruleMask & BooleanQuery::R1_REQUIRED_INLINE) != 0);
    if (row.required.front() == &ranked) { EXPECT_EQ(1u, view.optionalCount); }
  }
}

TEST_F(KnnBooleanDomainTest, selectionUsesTheDomainOfEachRole) {
  const std::vector<std::string> farIds{"2", "3"};
  EXPECT_TRUE(run([](Clauses& c) { return qb::boolean(c.mr, {c.near, c.range}); }).ids.empty());
  EXPECT_EQ(farIds, run([](Clauses& c) { return qb::boolean(c.mr, {c.near}, {}, {}, {c.range}); }).ids);

  auto ranked = run([](Clauses& c) { return qb::boolean(c.mr, {c.range}, {c.near}); });
  EXPECT_EQ(farIds, ranked.ids);
  EXPECT_FLOAT_EQ(0, ranked.scores.at("2"));
  EXPECT_FLOAT_EQ(0, ranked.scores.at("3"));

  EXPECT_TRUE(run([](Clauses& c) { return qb::boolean(c.mr, {}, {}, {}, {c.near, c.far}); }).ids.empty());
  EXPECT_TRUE(run([](Clauses& c) { return qb::boolean(c.mr, {}, {}, {}, {c.near, c.range}); }).ids.empty());
  EXPECT_EQ(farIds, run([](Clauses& c) {
    auto inner = qb::boolean(c.mr, {c.term}, {}, {}, {c.near});
    return qb::boolean(c.mr, {c.term, inner}, {}, {}, {c.range});
  }).ids);
  for (bool exclude : {false, true}) {
    EXPECT_EQ(farIds, run([&](Clauses& c) {
      auto inner = exclude ? qb::boolean(c.mr, {c.near}, {}, {c.blocked})
                           : qb::boolean(c.mr, {c.near}, {}, {}, {c.range});
      return qb::boolean(c.mr, {c.far}, {}, {}, {inner});
    }).ids);
  }
  for (bool rankedChild : {false, true}) {
    EXPECT_TRUE(run([&](Clauses& c) {
      auto inner = rankedChild ? qb::boolean(c.mr, {c.term}, {c.rank}, {}, {c.range})
                               : qb::boolean(c.mr, {c.term}, {}, {}, {c.range});
      return qb::boolean(c.mr, {c.near, inner});
    }).ids.empty());
  }
  EXPECT_TRUE(run([](Clauses& c) {
    auto negative = qb::boolean(c.mr, {}, {}, {c.blocked});
    return qb::boolean(c.mr, {qb::boolean(c.mr, {c.term, negative}), c.near});
  }).ids.empty());
  EXPECT_EQ(farIds, run([](Clauses& c) { return qb::boolean(c.mr, {c.near}, {}, {c.blocked}); }).ids);
  EXPECT_EQ(farIds, run([](Clauses& c) {
    return qb::boolean(c.mr, {c.near}, {}, {}, {qb::boolean(c.mr, {}, {}, {c.blocked})});
  }).ids);
  EXPECT_TRUE(run([](Clauses& c) {
    return qb::boolean(c.mr, {c.near, qb::boolean(c.mr, {}, {}, {c.blocked})});
  }).ids.empty());
}

TEST_F(KnnBooleanDomainTest, requiredComplementPostFiltersWithOrWithoutRanking) {
  for (bool ranked : {false, true}) {
    auto make = [&](Clauses& c) {
      auto child = ranked ? qb::boolean(c.mr, {qb::all()}, {c.rank}, {c.blocked})
                          : qb::boolean(c.mr, {qb::all()}, {}, {c.blocked});
      return qb::boolean(c.mr, {c.near, child});
    };
    auto hits = cache->counters().readerStableHits;
    EXPECT_EQ(0, run(make, Caller::COUNT).count);
    if (ranked) { EXPECT_GT(cache->counters().readerStableHits, hits); }
    EXPECT_TRUE(run(make).ids.empty());
  }
}

TEST_F(KnnBooleanDomainTest, warnsOnceForRequiredPostFilter) {
  std::vector<std::string> warning{"knn_required_post_filter"};
  auto filters = [](Clauses& c) {
    auto a = qb::boolean(c.mr, {c.near, c.range});
    auto b = qb::boolean(c.mr, {c.far, c.range});
    return qb::boolean(c.mr, {}, {}, {}, {a, b});
  };
  EXPECT_EQ(warning, run(filters, Caller::COUNT).warnings);
  auto hits = cache->counters().readerStableHits;
  EXPECT_EQ(warning, run(filters, Caller::COUNT).warnings);
  EXPECT_GT(cache->counters().readerStableHits, hits);
  EXPECT_EQ(warning, run([](Clauses& c) {
    return qb::boolean(c.mr, {c.range}, {c.near});
  }, Caller::COUNT).warnings);
  for (bool optional : {false, true}) {
    EXPECT_EQ(warning, run([&](Clauses& c) {
      auto negative = qb::boolean(c.mr, {}, {}, {c.blocked});
      return optional ? qb::boolean(c.mr, {negative}, {c.near})
                      : qb::boolean(c.mr, {c.near, negative});
    }, Caller::COUNT).warnings);
  }
  EXPECT_EQ(warning, run([](Clauses& c) {
    auto grouped = qb::boolean(c.mr, {}, {}, {c.blocked}, {c.range});
    auto selects = qb::boolean(c.mr, {c.term}, {}, {}, {c.near});
    return qb::boolean(c.mr, {grouped, selects});
  }).warnings);
  EXPECT_TRUE(run([](Clauses& c) {
    return qb::boolean(c.mr, {c.range, qb::boolean(c.mr, {}, {}, {c.near})});
  }).warnings.empty());
  EXPECT_TRUE(run([](Clauses& c) {
    return qb::boolean(c.mr, {qb::boolean(c.mr, {}, {qb::all()})}, {c.near});
  }).warnings.empty());
  SchemaBuilder schema;
  schema.field("items").type = api::FieldDef::FieldClass::NESTED;
  schema.set(helper.collection());
  EXPECT_EQ(warning, run([](Clauses& c) {
    return qb::boolean(c.mr, {c.near, qb::toParent(c.mr, "items", qb::all(), "none")});
  }).warnings);
  EXPECT_TRUE(run([](Clauses& c) {
    return qb::boolean(c.mr, {c.near}, {}, {}, {c.range});
  }).warnings.empty());
  EXPECT_TRUE(run([](Clauses& c) {
    return qb::boolean(c.mr, {qb::all()}, {c.near});
  }).warnings.empty());
  EXPECT_TRUE(run([](Clauses& c) {
    return qb::boolean(c.mr, {c.near, qb::constantScore(c.mr, c.range)});
  }).warnings.empty());
}

TEST_F(KnnQueryTest, booleanMinMatchWithRequiredConstrains) {
  CollectionHelper h("main");
  h.index(flatdoc("id", std::string("a"), "foo_w", "apple"), UpdateMessage::COMMIT);

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.countLimit();
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{qb::match(cur.mr(), "foo_w", "apple")},
      /*optional=*/{qb::match(cur.mr(), "foo_w", "banana")},
      /*prohibited=*/{}, /*filter=*/{}, /*minMatch=*/1);
  req->execute();

  // min_match composes with required clauses: the optional group is a real
  // constraint, and "banana" matches nothing here.
  ASSERT_EQ(req->responses.size(), 1u);
  EXPECT_FALSE(hasError(req->responses[0]->proto)) << req->errorMsg();
  EXPECT_EQ(0, req->getMatchCount());

  req->done();
}

// Deleting most of the docs still leaves k live neighbors.
TEST_F(KnnQueryTest, manyDeletes) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  // 6 docs at distances [0, .02, .08, .18, .32, .50] from query [1, 0].
  for (int i = 0; i < 6; i++) {
    h.index(flatdoc("id", "d" + std::to_string(i),
                    "embedding_v", std::vector<float>{1.0f - i * 0.1f, (float)i * 0.1f}));
  }
  h.commit({"*"});

  // Delete the four closest docs so only d4 and d5 can fill k.
  std::vector<std::string> dels{"d0", "d1", "d2", "d3"};
  h.deleteByIds(dels, UpdateMessage::COMMIT);

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {1.0f, 0.0f}, 2);
  req->execute();
  EXPECT_EQ(req->getMatchCount(), 2);
  auto ids = resultIds(*req);
  std::set<std::string> got(ids.begin(), ids.end());
  EXPECT_TRUE(got.count("d4"));
  EXPECT_TRUE(got.count("d5"));

  req->done();
}

// Missing aux index: indexing without ever calling build -> the field has no
// FAISS aux entry.  Query falls back to exact flat-over-column.
TEST_F(KnnQueryTest, missingAuxIndexFallsBackToColumnScan) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  // Index but DO NOT build an aux index (commit without selectors).
  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{1, 0, 0}),
          UpdateMessage::COMMIT);

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {1, 0, 0}, 5);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 1);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], "a");

  req->done();
}

TEST_F(KnnQueryTest, ivfPqAuxUsesColumnRescore) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  for (int i = 0; i < 160; i++) {
    float x = (float)i;
    h.index(flatdoc("id", "doc" + std::to_string(i),
                    "embedding_v", std::vector<float>{x, x * 0.01f, x * 0.02f, x * 0.03f}));
  }
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {0, 0, 0, 0}, 5,
                         /*nprobe=*/4, /*refineCandidates=*/320);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 5);
  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 5u);
  ASSERT_EQ(scores.size(), 5u);
  for (int i = 0; i < 5; i++) {
    EXPECT_EQ(ids[(size_t)i], "doc" + std::to_string(i));
  }
  EXPECT_NEAR(scores[0], 1.0f, 1e-5);
  for (size_t i = 1; i < scores.size(); i++) {
    EXPECT_GT(scores[i - 1], scores[i]);
  }

  req->done();
}

TEST_F(KnnQueryTest, ivfPqApproximateRecallAtOneProbe) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  for (int cluster = 0; cluster < 4; cluster++) {
    for (int i = 0; i < 80; i++) {
      float base = (float)(cluster * 1000);
      float off = (float)i * 0.01f;
      h.index(flatdoc("id", "c" + std::to_string(cluster) + "_" + std::to_string(i),
                      "embedding_v", std::vector<float>{base + off, off, 0.0f, 0.0f}));
    }
  }
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {2000, 0, 0, 0}, 5,
                         /*nprobe=*/1, /*refineCandidates=*/40);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 5);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 5u);
  std::set<std::string> exactTop{"c2_0", "c2_1", "c2_2", "c2_3", "c2_4"};
  int hits = 0;
  for (const auto& id : ids) {
    if (exactTop.count(id)) hits++;
  }
  EXPECT_GE(hits, 3) << "IVF+PQ one-probe recall should recover most exact top hits";

  req->done();
}

// exact=true is a result contract: true top-k regardless of which ANN index
// exists or what nprobe/refine say.  The data makes the ANN path miss by
// construction: two tight blobs (nlist=2) plus one "outlier" vector at 600,
// which k-means must assign to blob B's list (600 is closer to ~1000 than to
// ~0).  The query at 400 is closer to blob A's centroid, so nprobe=1 probes
// only A - the outlier, the true nearest doc by a 2x margin, is structurally
// invisible to the approximate path.  exact must recover it.
TEST_F(KnnQueryTest, exactBypassesApproximateIndex) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(2, 2, 2), 4);

  for (int i = 0; i < 80; i++) {
    float off = (float)i * 0.01f;
    h.index(flatdoc("id", "a" + std::to_string(i),
                    "embedding_v", std::vector<float>{off, 0.0f, 0.0f, 0.0f}));
    h.index(flatdoc("id", "b" + std::to_string(i),
                    "embedding_v", std::vector<float>{1000.0f + off, 0.0f, 0.0f, 0.0f}));
  }
  h.index(flatdoc("id", std::string("outlier"),
                  "embedding_v", std::vector<float>{600.0f, 0.0f, 0.0f, 0.0f}));
  h.commit({"*"});

  // Approximate at nprobe=1: probes blob A's list only; the outlier (true #1,
  // distance 200 vs blob A's best ~399) cannot appear.
  auto* approx = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                            /*nprobe=*/1, /*refineCandidates=*/40);
  approx->execute();
  auto approxIds = resultIds(*approx);
  ASSERT_EQ(approxIds.size(), 5u);
  for (const auto& id : approxIds) {
    EXPECT_NE(id, "outlier") << "nprobe=1 should be unable to reach the outlier's list";
  }
  approx->done();

  // exact: identical request plus the contract flag; hostile nprobe/refine
  // are ignored and the true top-5 comes back in order.
  auto* req = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                         /*nprobe=*/1, /*refineCandidates=*/40, /*exact=*/true);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 5);
  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 5u);
  EXPECT_EQ(ids[0], "outlier");
  for (int i = 1; i < 5; i++) {
    EXPECT_EQ(ids[(size_t)i], "a" + std::to_string(80 - i));  // a79, a78, a77, a76
  }
  ASSERT_EQ(scores.size(), 5u);
  for (size_t i = 1; i < scores.size(); i++) {
    EXPECT_GT(scores[i - 1], scores[i]);
  }

  req->done();
}

TEST_F(KnnQueryTest, minScanFractionFloorsExplicitNProbe) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(2, 2, 2), 4);

  for (int i = 0; i < 80; i++) {
    float off = (float)i * 0.01f;
    h.index(flatdoc("id", "a" + std::to_string(i),
                    "embedding_v", std::vector<float>{off, 0.0f, 0.0f, 0.0f}));
    h.index(flatdoc("id", "b" + std::to_string(i),
                    "embedding_v", std::vector<float>{1000.0f + off, 0.0f, 0.0f, 0.0f}));
  }
  h.index(flatdoc("id", std::string("outlier"),
                  "embedding_v", std::vector<float>{600.0f, 0.0f, 0.0f, 0.0f}));
  h.commit({"*"});

  auto* narrow = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                            /*nprobe=*/1, /*refineCandidates=*/40);
  narrow->execute();
  auto narrowIds = resultIds(*narrow);
  narrow->done();
  ASSERT_EQ(narrowIds.size(), 5u);
  for (const auto& id : narrowIds) {
    EXPECT_NE(id, "outlier");
  }

  auto* floor = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                           /*nprobe=*/1, /*refineCandidates=*/200,
                           /*exact=*/false, /*minScanFraction=*/1.0f);
  floor->execute();
  auto floorIds = resultIds(*floor);
  floor->done();

  auto* exact = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                           /*nprobe=*/1, /*refineCandidates=*/200, /*exact=*/true);
  exact->execute();
  auto exactIds = resultIds(*exact);
  exact->done();

  ASSERT_EQ(floorIds.size(), 5u);
  EXPECT_EQ(floorIds[0], "outlier");
  EXPECT_EQ(floorIds, exactIds);
}

// Regression: nprobe=0 (the default) must NOT silently probe every IVF list.
// The default scan fraction is anchored on the reference index's own default
// (1/sqrt(referenceBreadth) = N^-0.25), a lean start, not a full scan.  Same
// hostile geometry as exactBypassesApproximateIndex: two tight blobs (nlist=2)
// plus an outlier at 600 that k-means assigns to blob B's list; the query at
// 400 sits in blob A's list.  refine_candidates is held below blob A's doc
// count so the host fills its candidate target from blob A alone and does not
// auto-deepen into blob B - a default that full-scanned would surface the
// outlier (its true #1), so its absence proves the default stayed lean.
// min_scan_fraction=1 over the same request recovers it, confirming the corpus
// would reveal a full scan if one happened.
TEST_F(KnnQueryTest, defaultNProbeStaysLeanNotFullScan) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(2, 2, 2), 4);

  for (int i = 0; i < 80; i++) {
    float off = (float)i * 0.01f;
    h.index(flatdoc("id", "a" + std::to_string(i),
                    "embedding_v", std::vector<float>{off, 0.0f, 0.0f, 0.0f}));
    h.index(flatdoc("id", "b" + std::to_string(i),
                    "embedding_v", std::vector<float>{1000.0f + off, 0.0f, 0.0f, 0.0f}));
  }
  h.index(flatdoc("id", std::string("outlier"),
                  "embedding_v", std::vector<float>{600.0f, 0.0f, 0.0f, 0.0f}));
  h.commit({"*"});

  auto* dflt = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                          /*nprobe=*/0, /*refineCandidates=*/40);
  dflt->execute();
  auto dfltIds = resultIds(*dflt);
  dflt->done();
  ASSERT_EQ(dfltIds.size(), 5u);
  for (const auto& id : dfltIds) {
    EXPECT_NE(id, "outlier")
        << "nprobe=0 must stay at the lean index default, not probe every list";
  }

  auto* full = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                          /*nprobe=*/0, /*refineCandidates=*/200,
                          /*exact=*/false, /*minScanFraction=*/1.0f);
  full->execute();
  auto fullIds = resultIds(*full);
  full->done();
  ASSERT_EQ(fullIds.size(), 5u);
  EXPECT_EQ(fullIds[0], "outlier")
      << "min_scan_fraction=1 forces the exhaustive scan the default must avoid";
}

// The nprobe=0 default scales with dims (defaultAnnBreadthDimFactor): 512
// dims is factor 2 over the 128-dim reference, so the default scans about
// twice the vectors of the unscaled rule, while an explicit nprobe is pinned.
TEST_F(KnnQueryTest, defaultNProbeScalesWithDims) {
  EXPECT_EQ(1.0, KnnQuery::defaultAnnBreadthDimFactor(96));
  EXPECT_EQ(1.0, KnnQuery::defaultAnnBreadthDimFactor(128));
  EXPECT_DOUBLE_EQ(2.0, KnnQuery::defaultAnnBreadthDimFactor(512));
  EXPECT_EQ(KnnQuery::ANN_BREADTH_MAX_DIM_FACTOR, KnnQuery::defaultAnnBreadthDimFactor(8192));

  ForceIvfGuard forceIvf;
  IvfTestGuard guard;
  CollectionHelper h("main");
  constexpr int32_t dims = 512;
  installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(32), dims);
  std::mt19937 rng(7);
  std::normal_distribution<float> gauss;
  std::vector<Doc> docs;
  for (int i = 0; i < 1024; i++) {
    std::vector<float> v(dims);
    for (auto& x : v) x = gauss(rng);
    docs.push_back(flatdoc("id", std::to_string(i), "embedding_v", v));
  }
  h.indexAll(docs);
  h.commit({"*"});
  std::vector<float> query(dims);
  for (auto& x : query) x = gauss(rng);

  // Explicit refine_candidates keeps the pool below the probed vectors, so
  // neither run deepens and the scanned count is the default budget itself.
  auto scanned = [&](int32_t nprobe) {
    KnnQuery::Stats stats;
    SearchOverridesGuard statsGuard(KnnQuery::statsForTests);
    KnnQuery::statsForTests = &stats;
    auto* req = makeKnnReq(*luxirNode, "embedding_v", query, 5, nprobe, /*refineCandidates=*/20);
    req->execute();
    EXPECT_EQ(5u, resultIds(*req).size());
    req->done();
    EXPECT_EQ(1, stats.rounds.load());
    return stats.vectors.load();
  };
  int64_t scaledDefault = scanned(0);
  int64_t scaledPinned = scanned(4);
  SearchOverridesGuard dimsGuard(KnnQuery::defaultAnnBreadthReferenceDims);
  KnnQuery::defaultAnnBreadthReferenceDims = 0;
  int64_t plainDefault = scanned(0);
  EXPECT_EQ(scaledPinned, scanned(4));
  EXPECT_GE(scaledDefault, plainDefault * 3 / 2) << plainDefault;
  EXPECT_LE(scaledDefault, plainDefault * 3) << plainDefault;
}

TEST_F(KnnQueryTest, filteredCoverageBudgetAndCaps) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::tuning.filteredCoverageAlpha);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(16, 2, 2), 4);
  std::mt19937 rng(32);
  std::normal_distribution<float> gauss;
  std::vector<Doc> docs;
  for (int i = 0; i < 1024; i++) docs.push_back(flatdoc("id", std::to_string(i),
      "all_s", "yes", "keep_s", i % 8 == 0 ? "yes" : "no", "tiny_s", i < 3 ? "yes" : "no",
      "embedding_v", std::vector<float>{gauss(rng), gauss(rng), gauss(rng), gauss(rng)}));
  h.indexAll(docs);
  h.commit({"*"});
  struct Result { std::vector<std::string> ids; int64_t lists, live, target, units, rounds; double budget; };
  auto run = [&](double alpha, std::string_view filter, int nprobe = 0, float floor = 0, int k = 5) {
    KnnQuery::tuning.filteredCoverageAlpha = alpha;
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs();
    configKnn(cur, "embedding_v", {0, 0, 0, 0}, k, nprobe, 12, false, floor);
    if (!filter.empty()) addMatchFilter(cur, filter, "yes");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    KnnQuery::statsForTests = nullptr;
    return Result{resultIds(*req), stats.firstRoundLists.load(), stats.firstRoundLiveVectors.load(),
        stats.targetDocs.load(), stats.targetUnits.load(), stats.rounds.load(), stats.initialBudget.load()};
  };
  auto old = run(0, ""), unchanged = run(0.5, ""), all = run(0.5, "all_s");
  for (const auto& r : {unchanged, all}) {
    EXPECT_EQ(old.ids, r.ids);
    EXPECT_EQ(old.lists, r.lists);
    EXPECT_EQ(old.live, r.live);
    EXPECT_DOUBLE_EQ(old.budget, r.budget);
    EXPECT_EQ(1, r.rounds);
  }
  // Independently reproduce the unfiltered allocation against the real IVF.
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  auto aux = reader->segments()[0].getAuxReader("vec.embedding_v");
  auto* index = dynamic_cast<faiss::IndexIVF*>(((VectorAuxReader*)aux.get())->getFaissIndex());
  ASSERT_NE(nullptr, index);
  std::vector<float> distances(index->nlist);
  std::vector<faiss::idx_t> lists(index->nlist);
  std::array<float, 4> q{};
  index->quantizer->search(1, q.data(), (faiss::idx_t)index->nlist, distances.data(), lists.data());
  int64_t expectedLists = 0, expectedLive = 0;
  double cost = 0;
  while (cost + 1e-15 < old.budget && expectedLists < (int64_t)lists.size()) {
    int64_t size = (int64_t)index->invlists->list_size((size_t)lists[(size_t)expectedLists++]);
    expectedLive += size;
    cost += (double)size / 1024;
  }
  EXPECT_EQ(expectedLists, old.lists);
  EXPECT_EQ(expectedLive, old.live);
  auto lean = run(0, "keep_s"), expanded = run(0.5, "keep_s");
  EXPECT_DOUBLE_EQ(std::min(1.0, old.budget * std::sqrt(8.0)), expanded.budget);
  EXPECT_GT(expanded.live, lean.live);
  auto pin = run(0, "keep_s", 2), pinScaled = run(0.5, "keep_s", 2);
  EXPECT_EQ(pin.ids, pinScaled.ids);
  EXPECT_EQ(pin.live, pinScaled.live);
  EXPECT_EQ(pin.lists, pinScaled.lists);
  EXPECT_DOUBLE_EQ(pin.budget, pinScaled.budget);
  auto floored = run(0.5, "keep_s", 0, 0.9f);
  EXPECT_GE(floored.live, 1024 * 0.9);
  auto tiny = run(0.5, "tiny_s", 0, 0, 10);
  EXPECT_EQ(3, tiny.target);
  EXPECT_EQ(3, tiny.units);
  EXPECT_EQ(3u, tiny.ids.size());
  EXPECT_EQ(1, tiny.rounds);
  auto quarter = run(0, "", 1, 0.25f);
  docs.clear();
  for (int i = 0; i < 1024; i++) docs.push_back(flatdoc("id", "flat" + std::to_string(i),
      "embedding_v", std::vector<float>{1000, 1000, 1000, 1000}));
  h.indexAll(docs, UpdateMessage::COMMIT);
  auto mixed = run(0.5, "", 1, 0.25f);
  EXPECT_EQ(quarter.live, mixed.live);
  EXPECT_EQ(quarter.lists, mixed.lists);
  EXPECT_EQ(quarter.ids, mixed.ids);
  EXPECT_DOUBLE_EQ(0.25, mixed.budget);
  h.deleteByIds({"0", "1", "2"}, UpdateMessage::COMMIT);
  auto live = run(0, ""), liveScaled = run(0.5, "");
  EXPECT_EQ(live.ids, liveScaled.ids);
  EXPECT_EQ(live.lists, liveScaled.lists);
  EXPECT_EQ(live.live, liveScaled.live);
  EXPECT_DOUBLE_EQ(live.budget, liveScaled.budget);
}

TEST_F(KnnQueryTest, filterFillingOneSegmentKeepsTheMergedEffort) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests);
  CollectionHelper h("main");
  h.getIndexWriter()->setAutomaticMerges(false);
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(16, 2, 2), 4);
  std::mt19937 rng(32);
  std::normal_distribution<float> gauss;
  for (int seg = 0; seg < 4; seg++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 256; i++) docs.push_back(flatdoc("id", std::to_string(seg * 256 + i),
        "keep_s", seg == 0 ? "yes" : "no",
        "embedding_v", std::vector<float>{gauss(rng), gauss(rng), gauss(rng), gauss(rng)}));
    h.indexAll(docs, UpdateMessage::COMMIT);
  }
  auto budget = [&](bool filter, size_t segments) {
    EXPECT_EQ(segments, h.getIndexWriter()->snapshots.readers.getReader()->segments().size());
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs();
    configKnn(cur, "embedding_v", {0, 0, 0, 0}, 5, 0, 12, false, 0);
    if (filter) addMatchFilter(cur, "keep_s", "yes");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    KnnQuery::statsForTests = nullptr;
    return stats.initialBudget.load();
  };
  h.commit({"*"});
  double plain = budget(false, 4), split = budget(true, 4);
  EXPECT_DOUBLE_EQ(std::min(1.0, plain * std::sqrt(2.0)), split);
  CollectionHelper::UpdateBuilder merge;
  h.submit(merge.commit(true, 1));
  h.commit({"*"});
  EXPECT_DOUBLE_EQ(split, budget(true, 1));
}

TEST_F(KnnQueryTest, exactWitnessesDoNotReplaceFilteredCoverage) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::tuning.filteredCoverageAlpha,
                            VectorIndexBuilder::ivfTrainingPointsPerCentroid);
  // Each cluster must get its own list: train on every row.
  VectorIndexBuilder::ivfTrainingPointsPerCentroid = 1600;
  for (bool interval : {false, true}) {
    CollectionHelper h("main");
    h.clear();
    installVecSchema(h.collection(), api::VectorMetric::L2, interval ? rabitqAnn(4, 2) : pqAnn(4, 2, 1), 4);
    std::vector<Doc> docs;
    for (int i = 0; i < 1600; i++) docs.push_back(flatdoc("id", "b" + std::to_string(i),
        "keep_s", i >= 400 && i < 560 ? "yes" : "no", "embedding_v",
        std::vector<float>{(float)(i / 400 * 100) + (float)(i % 400) * 0.001f, 0, 0, 0}));
    h.indexAll(docs);
    h.commit({"*"});
    docs.clear();
    for (int i = 0; i < 100; i++) docs.push_back(flatdoc("id", "a" + std::to_string(i),
        "keep_s", "yes", "embedding_v", std::vector<float>{10000.0f + (float)i, 0, 0, 0}));
    h.indexAll(docs, UpdateMessage::COMMIT);
    auto run = [&](bool exact, int nprobe) {
      auto req = localReq(luxirNode->getSearchEngine());
      auto& cur = req->collection("main").topDocs();
      configKnn(cur, "embedding_v", {0, 0, 0, 0}, 5, nprobe, interval ? 0 : 10, exact);
      addMatchFilter(cur, "keep_s", "yes");
      req->execute();
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      return resultIds(*req);
    };
    auto exact = run(true, 0);
    KnnQuery::tuning.filteredCoverageAlpha = 0.5;
    KnnQuery::Stats pinned;
    KnnQuery::statsForTests = &pinned;
    auto pinIds = run(false, 1);
    EXPECT_EQ(1, pinned.firstRoundLists.load());
    EXPECT_EQ(0, pinned.scanned.load());
    EXPECT_EQ(0, pinned.newListSelectorPasses.load());
    EXPECT_EQ(100, pinned.vectorsScored.load());
    ASSERT_EQ(5u, pinIds.size());
    for (const auto& id : pinIds) { EXPECT_EQ('a', id[0]); }
    KnnQuery::Stats scaled;
    KnnQuery::statsForTests = &scaled;
    auto ids = run(false, 0);
    EXPECT_GE(scaled.firstRoundLiveVectors.load() + 1e-9, scaled.initialBudget.load() * 1600);
    EXPECT_GE(scaled.firstRoundLists.load(), 2);
    EXPECT_GT(scaled.scanned.load(), 0);
    EXPECT_EQ(exact, ids);
    EXPECT_EQ(1, scaled.rounds.load());
    // Even without initial expansion, exact witnesses cannot replace the
    // expected IVF yield. The flat population alone exceeds that target.
    KnnQuery::tuning.filteredCoverageAlpha = 0;
    KnnQuery::Stats lean;
    KnnQuery::statsForTests = &lean;
    EXPECT_EQ(exact, run(false, 0));
    EXPECT_GT(lean.rounds.load(), 1);
    EXPECT_GT(100, lean.targetExamined.load());
    EXPECT_GE(lean.newListSelectorPasses.load(), lean.targetExamined.load());
    EXPECT_EQ(100, lean.vectorsScored.load());
    KnnQuery::statsForTests = nullptr;
  }
}

TEST_F(KnnQueryTest, densePqBlockCountsBytesForEveryScoredCode) {
  ForceIvfGuard routing;
  IvfTestGuard ivf;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(1, 2, 2), 4);
  for (int i = 0; i < 256; i++) {
    int keep = i % 32 == 0 ? 0 : i == 1 ? 1 : 2;
    h.index(flatdoc("id", std::to_string(i), "keep_i", (int64_t)keep,
        "emb_v", std::vector<float>{(float)i + 1, 0, 0, 0}));
  }
  h.commit({"*"});

  for (int minimum : {1, 2}) {
    KnnQuery::Stats stats;
    SearchOverridesGuard saved(KnnQuery::statsForTests);
    KnnQuery::statsForTests = &stats;
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->topDocs("q");
    configKnn(cur, "emb_v", {0, 0, 0, 0}, 5, 1, 256);
    cur.filter(qb::range(cur.mr(), "keep_i", qb::valI64(cur.mr(), minimum), nullptr, nullptr, nullptr));
    req->execute(false);
    ASSERT_OK(req);
    const auto& work = stats.work;
    EXPECT_EQ(minimum == 1 ? 248 : 247, work.selectorPasses);
    EXPECT_EQ(minimum == 1 ? 256 : 247, work.pqScores);
    // One byte per PQ code and four floats per terminal read.
    EXPECT_EQ(work.pqScores + (work.seedReads + work.remainingReads) * 16, work.scoreBytes);
    std::vector<std::string> expected;
    for (int i = minimum; i < minimum + 5; i++) expected.push_back(std::to_string(i));
    EXPECT_EQ(expected, resultIds(*req));
  }
}

TEST_F(KnnQueryTest, filteredBreadthProjectsFromEligibleYield) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  ScanGrainGuard grains(32, 1);
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::tuning.filteredCoverageAlpha,
                            KnnQuery::tuning.breadthHeadroom, KnnQuery::tuning.breadthGrowth);
  for (bool interval : {false, true}) {
    SCOPED_TRACE(interval);
    CollectionHelper h("main");
    h.clear();
    installVecSchema(h.collection(), api::VectorMetric::L2, interval ? rabitqAnn(64, 2) : pqAnn(64, 2, 4), 4);
    std::vector<Doc> docs;
    for (int i = 0; i < 4096; i++) docs.push_back(flatdoc("id", std::to_string(i),
        "far_s", i >= 3584 ? "yes" : "no", "tail_s", i >= 4091 ? "yes" : "no",
        "spread_s", i % 8 == 0 ? "yes" : "no", "embedding_v", std::vector<float>{(float)i, 0, 0, 0}));
    h.indexAll(docs);
    h.commit({"*"});
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    auto aux = reader->segments()[0].getAuxReader("vec.embedding_v");
    ASSERT_NE(nullptr, aux);
    auto* index = dynamic_cast<faiss::IndexIVF*>(((VectorAuxReader*)aux.get())->getFaissIndex());
    ASSERT_NE(nullptr, index);
    std::array<float, 4> query{};
    std::vector<float> distances(index->nlist);
    std::vector<faiss::idx_t> lists(index->nlist);
    index->quantizer->search(1, query.data(), (faiss::idx_t)index->nlist, distances.data(), lists.data());
    std::vector<RecordedVectorRound> rounds;
    EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
    auto run = [&](std::string_view filter, bool exact = false, int nprobe = 0) {
      rounds.clear();
      KnnQuery::Stats stats;
      KnnQuery::statsForTests = &stats;
      auto req = localReq(h.getSearchEngine());
      auto& cur = req->collection("main").topDocs();
      configKnn(cur, "embedding_v", {0, 0, 0, 0}, 5, nprobe, interval ? 0 : 64, exact);
      addMatchFilter(cur, filter, "yes");
      req->execute(-1);
      EXPECT_OK(req);
      KnnQuery::statsForTests = nullptr;
      if (!exact) {
        int64_t selected = 0, visited = 0, passed = 0;
        std::set<int64_t> pooled;
        for (const auto& round : rounds) {
          EXPECT_EQ(VectorSearchRound::BREADTH, round.kind);
          int64_t physical = 0;
          for (int64_t i = 0; i < round.result.work.listSetups; i++)
            physical += (int64_t)index->invlists->list_size((size_t)lists[(size_t)selected++]);
          EXPECT_EQ(physical, round.result.work.physicalEntries);
          EXPECT_EQ(round.result.work.selectorPasses, round.result.work.newListSelectorPasses);
          visited += physical;
          passed += round.result.work.newListSelectorPasses;
          EXPECT_NEAR((double)visited / 4096, round.result.coveredFraction, 1e-12);
          for (const auto& hit : round.result.hits) pooled.insert(hit.valueRank);
        }
        EXPECT_EQ(visited, stats.codesVisited.load());
        EXPECT_EQ(passed, stats.newListSelectorPasses.load());
        EXPECT_EQ(0, stats.depthEntries.load());
        EXPECT_EQ(interval ? passed : 0, stats.oneBitScores.load());
        // Dense PQ blocks also score their few non-members in place.
        if (interval) { EXPECT_EQ(0, stats.pqScores.load()); }
        else { EXPECT_LE(passed, stats.pqScores.load()); EXPECT_LE(stats.pqScores.load(), visited); }
        if (!interval) { EXPECT_EQ((int64_t)pooled.size(), stats.terminalReads.load()); }
        if (nprobe == 0) {
          EXPECT_TRUE(passed + 1e-9 >= stats.targetExamined.load() || rounds.back().result.breadthExhausted);
        } else { EXPECT_EQ(1u, rounds.size()); }
      }
      return resultIds(*req);
    };
    KnnQuery::tuning.filteredCoverageAlpha = 0.5;
    KnnQuery::tuning.breadthHeadroom = 1.25;
    KnnQuery::tuning.breadthGrowth = 2;
    auto exact = run("far_s", true);
    EXPECT_EQ(exact, run("far_s"));
    ASSERT_GT(rounds.size(), 1u);
    EXPECT_EQ(0, rounds.front().result.work.newListSelectorPasses);
    EXPECT_TRUE(run("far_s", false, 1).empty());
    run("spread_s");
    EXPECT_EQ(1u, rounds.size());

    // Disable initial expansion to isolate growth. Both policies must reach
    // the last list for these five docs; only the number of rounds differs.
    KnnQuery::tuning.filteredCoverageAlpha = 0;
    auto tail = run("tail_s", true);
    KnnQuery::tuning.breadthHeadroom = KnnQuery::tuning.breadthGrowth = 0;
    EXPECT_EQ(tail, run("tail_s"));
    size_t oneListRounds = rounds.size();
    double coverage = rounds.back().result.coveredFraction;
    KnnQuery::tuning.breadthHeadroom = 1.25;
    KnnQuery::tuning.breadthGrowth = 2;
    EXPECT_EQ(tail, run("tail_s"));
    EXPECT_NEAR(coverage, rounds.back().result.coveredFraction, 1e-12);
    EXPECT_LE(rounds.size(), 5u);
    EXPECT_GT(oneListRounds, rounds.size() * 3);
  }
}

TEST_F(KnnQueryTest, mixedIndexedAndBelowThresholdCompositionMatchesExact) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/2);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(2, 1, 1), 4);

  for (int i = 0; i < 80; i++) {
    h.index(flatdoc("id", "big" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});

  VectorIndexBuilder::ivfBuildThresholdScanCost = 1000;
  h.index(flatdoc("id", std::string("tiny0"),
                  "embedding_v", std::vector<float>{100.0f, 0.0f, 0.0f, 0.0f}));
  h.index(flatdoc("id", std::string("tiny1"),
                  "embedding_v", std::vector<float>{101.0f, 0.0f, 0.0f, 0.0f}));
  h.commit();

  auto* approx = makeKnnReq(*luxirNode, "embedding_v", {101, 0, 0, 0}, 5,
                            /*nprobe=*/2, /*refineCandidates=*/200);
  approx->execute();
  auto approxIds = resultIds(*approx);
  approx->done();

  auto* exact = makeKnnReq(*luxirNode, "embedding_v", {101, 0, 0, 0}, 5,
                           /*nprobe=*/2, /*refineCandidates=*/200, /*exact=*/true);
  exact->execute();
  auto exactIds = resultIds(*exact);
  exact->done();

  ASSERT_EQ(exactIds.size(), 5u);
  EXPECT_EQ(exactIds[0], "tiny1");
  EXPECT_EQ(exactIds[1], "tiny0");
  EXPECT_EQ(approxIds, exactIds);
}

TEST_F(KnnQueryTest, perSegmentExactBypassesApproximateMiss) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(2, 2, 2), 4);

  for (int i = 0; i < 80; i++) {
    float off = (float)i * 0.01f;
    h.index(flatdoc("id", "a" + std::to_string(i),
                    "embedding_v", std::vector<float>{off, 0.0f, 0.0f, 0.0f}));
    h.index(flatdoc("id", "b" + std::to_string(i),
                    "embedding_v", std::vector<float>{1000.0f + off, 0.0f, 0.0f, 0.0f}));
  }
  h.index(flatdoc("id", std::string("outlier"),
                  "embedding_v", std::vector<float>{600.0f, 0.0f, 0.0f, 0.0f}));
  h.commit({"*"});

  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "far" + std::to_string(i),
                    "embedding_v", std::vector<float>{2000.0f + (float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit();

  auto* approx = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                            /*nprobe=*/1, /*refineCandidates=*/40);
  approx->execute();
  auto approxIds = resultIds(*approx);
  approx->done();
  ASSERT_EQ(approxIds.size(), 5u);
  for (const auto& id : approxIds) {
    EXPECT_NE(id, "outlier") << "segment-local nprobe=1 should miss the outlier list";
  }

  auto* exact = makeKnnReq(*luxirNode, "embedding_v", {400, 0, 0, 0}, 5,
                           /*nprobe=*/1, /*refineCandidates=*/40, /*exact=*/true);
  exact->execute();
  auto exactIds = resultIds(*exact);
  exact->done();
  ASSERT_EQ(exactIds.size(), 5u);
  EXPECT_EQ(exactIds[0], "outlier");
}

// Milestone-3 scan parallelism: with the scan grain forced to 1, every
// selected IVF list becomes its own (segment, list-range) task and every
// segment's rescore bucket its own task.  Chunk boundaries and the
// top-candidates cut are total-order deterministic, so a parallel run must
// be BIT-IDENTICAL to a serial run of the same query - ids and scores - and
// with min_scan_fraction=1 (a genuine full-breadth pin: every list of every
// segment is selected, independent of k-means placement) plus a rescore pool
// covering the corpus, identical to the exact contract too.  Mixed
// composition (TWO IVF segments, both committed with a build selector, plus
// one aux-less flat segment), sparse no-vector docs, and post-build deletes
// all ride along.
TEST_F(KnnQueryTest, parallelChunkedScanMatchesSerialAndExact) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  ScanGrainGuard grains(/*scanGrainVectors=*/1, /*rescoreGrainCandidates=*/1);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  // 160 vectors per segment: above the PQ training floor (39 * 2^bits =
  // 156 at bits=2) so these segments genuinely build IVF - below it the
  // builder silently falls back to flat and this test would pass without
  // exercising IVF chunking at all (asserted below).
  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "a" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
    if (i % 7 == 0) h.index(flatdoc("id", "ga" + std::to_string(i)));
  }
  h.commit({"*"});

  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "b" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i + 0.5f, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(reader->segments().size(), 2u);
    ASSERT_NE(reader->segments()[0].getAuxReader("vec.embedding_v"), nullptr)
        << "segment 0 fell back to flat (below IVF training floor)";
    ASSERT_NE(reader->segments()[1].getAuxReader("vec.embedding_v"), nullptr)
        << "segment 1 fell back to flat (below IVF training floor)";
  }

  // Plain commit: no aux build for this segment, so it scans flat.
  h.index(flatdoc("id", std::string("tiny0"),
                  "embedding_v", std::vector<float>{40.25f, 0.0f, 0.0f, 0.0f}));
  h.commit();

  std::vector<std::string> dels{"a40", "b40"};
  h.deleteByIds(dels, UpdateMessage::COMMIT);

  std::vector<float> queryVec{40.3f, 0.0f, 0.0f, 0.0f};
  // refine_candidates covers every live vector, so the terminal rescore is
  // exhaustive and exact parity is guaranteed, not k-means-placement luck.
  auto* par = makeKnnReq(*luxirNode, "embedding_v", queryVec, 10,
                         /*nprobe=*/0, /*refineCandidates=*/400,
                         /*exact=*/false, /*minScanFraction=*/1.0f);
  par->execute(/*parallel=*/true);
  auto parIds = resultIds(*par);
  auto parScores = resultScores(*par);
  par->done();

  auto* ser = makeKnnReq(*luxirNode, "embedding_v", queryVec, 10,
                         /*nprobe=*/0, /*refineCandidates=*/400,
                         /*exact=*/false, /*minScanFraction=*/1.0f);
  ser->execute(/*parallel=*/false);
  auto serIds = resultIds(*ser);
  auto serScores = resultScores(*ser);
  ser->done();

  auto* exact = makeKnnReq(*luxirNode, "embedding_v", queryVec, 10,
                           /*nprobe=*/0, /*refineCandidates=*/400, /*exact=*/true);
  exact->execute();
  auto exactIds = resultIds(*exact);
  exact->done();

  ASSERT_EQ(parIds.size(), 10u);
  EXPECT_EQ(parIds, serIds);
  EXPECT_EQ(parScores, serScores);
  EXPECT_EQ(parIds, exactIds);
  EXPECT_EQ(parIds[0], "tiny0");  // 0.05 away, served by the flat segment
  for (const auto& id : parIds) {
    EXPECT_NE(id, "a40") << "deleted doc must not appear";
    EXPECT_NE(id, "b40") << "deleted doc must not appear";
  }
}

// Same parallel == serial identity for multi-valued fields, where the
// candidate cut, cross-segment merge, doc collapse, and per-segment rescore
// buckets all interact.  A small refine_candidates pin makes the bounded
// approximate cut actually bite (kReq well below the pooled vector count).
TEST_F(KnnQueryTest, parallelMultiValuedIvfMatchesSerial) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  ScanGrainGuard grains(/*scanGrainVectors=*/1, /*rescoreGrainCandidates=*/1);
  CollectionHelper h("main");
  for (const auto& ann : {pqAnn(4, 2, 2), rabitqAnn(4)}) {
    h.clear();
    installMultiVecSchema(h.collection(), api::VectorMetric::L2, ann, 4);

    // Vector counts (180 and 160) sit above the PQ training floor of 156.
    for (int i = 0; i < 60; i++) {
      float base = (float)i;
      h.index(flatdoc("id", "a" + std::to_string(i), "emb_vs",
                      std::vector<std::vector<float>>{
                        {base, 0.0f, 0.0f, 0.0f},
                        {base, 1.0f, 0.0f, 0.0f},
                        {base, 2.0f, 0.0f, 0.0f}}));
    }
    h.commit({"*"});
    for (int i = 0; i < 80; i++) {
      float base = (float)i + 0.5f;
      h.index(flatdoc("id", "b" + std::to_string(i), "emb_vs",
                      std::vector<std::vector<float>>{
                        {base, 0.0f, 0.0f, 0.0f},
                        {base, 1.0f, 0.0f, 0.0f}}));
    }
    h.commit({"*"});
    {
      auto reader = h.getIndexWriter()->snapshots.readers.getReader();
      ASSERT_EQ(reader->segments().size(), 2u);
      ASSERT_NE(reader->segments()[0].getAuxReader("vec.emb_vs"), nullptr)
          << "segment 0 fell back to flat (below IVF training floor)";
      ASSERT_NE(reader->segments()[1].getAuxReader("vec.emb_vs"), nullptr)
          << "segment 1 fell back to flat (below IVF training floor)";
    }

    std::vector<float> queryVec{20.2f, 0.0f, 0.0f, 0.0f};
    auto* par = makeKnnReq(*luxirNode, "emb_vs", queryVec, 10,
                           /*nprobe=*/4, /*refineCandidates=*/20);
    par->execute(/*parallel=*/true);
    auto parIds = resultIds(*par);
    auto parScores = resultScores(*par);
    par->done();

    auto* ser = makeKnnReq(*luxirNode, "emb_vs", queryVec, 10,
                           /*nprobe=*/4, /*refineCandidates=*/20);
    ser->execute(/*parallel=*/false);
    auto serIds = resultIds(*ser);
    auto serScores = resultScores(*ser);
    ser->done();

    ASSERT_EQ(parIds.size(), 10u) << "k docs guaranteed despite the candidate cut";
    EXPECT_EQ(parIds, serIds);
    EXPECT_EQ(parScores, serScores);
  }
}

// Parallel mode must reach a kNN nested inside a boolean clause:
// BooleanQuery::prepare rebuilds the child PrepareContext, and dropping
// ctx.fanout there would leave hybrid boolean+kNN queries silently
// single-threaded (results are identical either way, so the spawn counter is
// the only observable).
TEST_F(KnnQueryTest, booleanNestedKnnPropagatesParallelism) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  ScanGrainGuard grains(/*scanGrainVectors=*/1, /*rescoreGrainCandidates=*/1);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "a" + std::to_string(i), "foo_w", "apple",
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});
  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "b" + std::to_string(i), "foo_w", "apple",
                    "embedding_v", std::vector<float>{(float)i + 0.5f, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_NE(reader->segments()[0].getAuxReader("vec.embedding_v"), nullptr)
        << "segment 0 fell back to flat (below IVF training floor)";
  }

  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.limit(10).countLimit().fields({"id"});
  cur.rawQuery() = qb::boolean(cur.mr(),
      /*required=*/{qb::match(cur.mr(), "foo_w", "apple"),
                    qb::knn(cur.mr(), "embedding_v", {40.3f, 0.0f, 0.0f, 0.0f}, 5,
                            /*nprobe=*/0, /*exact=*/false, /*refineCandidates=*/0,
                            /*minScanFraction=*/1.0f)});

  int64_t before = KnnQuery::parallelScanRoundsForTests.load(std::memory_order_relaxed);
  req->execute(/*parallel=*/true);
  EXPECT_GT(KnnQuery::parallelScanRoundsForTests.load(std::memory_order_relaxed), before)
      << "nested kNN never spawned parallel scan tasks";
  EXPECT_EQ(req->getMatchCount(), 5);
  req->done();
}

// max_parallel 0 (the default) fans out kNN scan units and IVF rescore
// buckets once they earn credit, with the same ids and scores as 1 and -1.
TEST_F(KnnQueryTest, adaptiveFanoutPublishesScanAndRescore) {
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  ScanGrainGuard grains(/*scanGrainVectors=*/1, /*rescoreGrainCandidates=*/1);
  CollectionHelper h("main");
  auto check = [&](bool exact, int32_t nprobe, bool rescores) {
    std::vector<float> queryVec{40.3f, 0.5f, 0.0f, 0.0f};
    auto run = [&](int32_t maxParallel) {
      auto* req = makeKnnReq(*luxirNode, "embedding_v", queryVec, 10, nprobe, 0, exact);
      req->execute(maxParallel);
      auto out = std::make_pair(resultIds(*req), resultScores(*req));
      req->done();
      return out;
    };
    auto serial = run(1);
    int64_t scans = KnnQuery::parallelScanRoundsForTests.load();
    int64_t rescoreStages = KnnQuery::parallelRescoreStagesForTests.load();
    auto adaptive = run(0);
    EXPECT_GT(KnnQuery::parallelScanRoundsForTests.load(), scans);
    EXPECT_EQ(rescores, KnnQuery::parallelRescoreStagesForTests.load() > rescoreStages);
    ASSERT_EQ(serial.first.size(), 10u);
    EXPECT_EQ(serial, adaptive);
    EXPECT_EQ(serial, run(-1));
  };
  auto indexSegments = [&](int docs) {
    for (int seg = 0; seg < 3; seg++) {
      for (int i = 0; i < docs; i++) {
        h.index(flatdoc("id", std::to_string(seg) + "_" + std::to_string(i), "embedding_v",
                        std::vector<float>{(float)i + 0.25f * (float)seg, (float)seg, 0.0f, 0.0f}));
      }
      h.commit({"*"});
    }
    ASSERT_EQ(h.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 3u);
  };
  {
    SCOPED_TRACE("exact over flat segments");
    installVecSchema(h.collection(), api::VectorMetric::L2, std::nullopt, 4);
    indexSegments(60);
    check(/*exact=*/true, /*nprobe=*/0, /*rescores=*/false);
  }
  {
    SCOPED_TRACE("IVF-PQ scan and rescore");
    ForceIvfGuard forceIvf;
    IvfTestGuard guard(/*minTraining=*/16);
    h.clear();
    installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
    indexSegments(160);
    ASSERT_NE(h.getIndexWriter()->snapshots.readers.getReader()->segments()[0].getAuxReader("vec.embedding_v"), nullptr);
    check(/*exact=*/false, /*nprobe=*/4, /*rescores=*/true);
  }
}

// One segment's rescore bucket splits into grain-sized pieces by position, so
// a single-segment IVF search publishes its terminal reads under 0 too, with
// the same ids and scores as 1 and -1.
TEST_F(KnnQueryTest, adaptiveFanoutPublishesSplitRescoreBuckets) {
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  ScanGrainGuard grains(/*scanGrainVectors=*/1 << 20, /*rescoreGrainCandidates=*/2);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 320; i++)
    h.index(flatdoc("id", std::to_string(i), "embedding_v", std::vector<float>{(float)i * 0.5f, (float)(i % 3), 0.0f, 0.0f}));
  h.commit({"*"});
  ASSERT_EQ(h.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 1u);
  std::vector<float> queryVec{40.3f, 0.5f, 0.0f, 0.0f};
  auto run = [&](int32_t maxParallel) {
    auto* req = makeKnnReq(*luxirNode, "embedding_v", queryVec, 10, 4, 0, false);
    req->execute(maxParallel);
    auto out = std::make_pair(resultIds(*req), resultScores(*req));
    req->done();
    return out;
  };
  auto serial = run(1);
  ASSERT_EQ(serial.first.size(), 10u);
  int64_t before = KnnQuery::parallelRescoreStagesForTests.load();
  EXPECT_EQ(serial, run(0));
  // Cached lists rescore through staged reads instead.
  if (!cachedStorage()) {
    EXPECT_GT(KnnQuery::parallelRescoreStagesForTests.load(), before);
  }
  EXPECT_EQ(serial, run(-1));
}

// One large flat segment (the usual shape after merges) splits its exact scan
// into rank ranges at the production grains, so it fans out under 0 and -1
// instead of running as one unit; ranges return what the serial scan does,
// with and without deletes (the filtered sequential arm).
TEST_F(KnnQueryTest, exactScanOfOneSegmentSplitsIntoRankRanges) {
  FanoutGrainGuard grain(50'000);  // the server default, search.fanout-grain-us 50
  FanoutLoadGuard load;
  constexpr int dims = 1024;
  int docs = 2 * (int)std::max<int64_t>(KnnQuery::scanTaskGrainVectors, KnnQuery::flatScanTaskGrainValues / dims) + 100;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, std::nullopt, dims);
  uint32_t state = 7;
  auto next = [&] { state = state * 1664525u + 1013904223u; return (float)(state >> 8) / (float)(1u << 24); };
  std::vector<float> queryVec(dims);
  for (auto& v : queryVec) v = next();
  for (int i = 0; i < docs; i++) {
    std::vector<float> vec(dims);
    for (auto& v : vec) v = next();
    h.index(flatdoc("id", std::to_string(i), "embedding_v", vec));
  }
  h.commit({"*"});
  ASSERT_EQ(h.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 1u);
  auto check = [&]() -> std::vector<std::string> {
    auto run = [&](int32_t maxParallel) {
      auto* req = makeKnnReq(*luxirNode, "embedding_v", queryVec, 10, 0, 0, /*exact=*/true);
      req->execute(maxParallel);
      auto out = std::make_pair(resultIds(*req), resultScores(*req));
      req->done();
      return out;
    };
    auto serial = run(1);
    EXPECT_EQ(serial.first.size(), 10u);
    for (int32_t maxParallel : {0, -1}) {
      SCOPED_TRACE(maxParallel);
      int64_t scans = KnnQuery::parallelScanRoundsForTests.load();
      EXPECT_EQ(serial, run(maxParallel));
      EXPECT_GT(KnnQuery::parallelScanRoundsForTests.load(), scans);
    }
    return serial.first;
  };
  auto before = check();
  std::vector<std::string> del{before[0], std::to_string(docs - 1)};
  h.deleteByIds(del, UpdateMessage::COMMIT);
  auto after = check();
  ASSERT_EQ(before.size(), 10u);
  ASSERT_EQ(after.size(), 10u);
  EXPECT_EQ(std::vector<std::string>(before.begin() + 1, before.begin() + 10),
            std::vector<std::string>(after.begin(), after.begin() + 9));
}

// Every flat scan shape splits into ranges and returns what the whole scan
// does: dense, sparse and multi-valued fields; no filter, a probed filter and
// a walked filter (member ranges); deletes; ties that cross range boundaries;
// group collapse; under 0, 1 and -1. Grains of 8 force many ranges per
// segment, and a multi-valued run never splits.
TEST_F(KnnQueryTest, flatScanRangesMatchWholeScan) {
  FanoutLoadGuard load;
  FanoutGrainGuard grain(1);
  ScanGrainGuard grains(/*scanGrainVectors=*/8, /*rescoreGrainCandidates=*/1);
  SearchOverridesGuard saved(KnnQuery::flatScanTaskGrainValues, KnnQuery::tuning.flatDomainDensityThreshold,
                             KnnQuery::tuning.scanWindowBytes);
  // Deferred columns align ranges to scan windows: 8 vectors here.
  KnnQuery::tuning.scanWindowBytes = 128;
  CollectionHelper h("main");
  SchemaBuilder b;
  auto vector = [&](const char* name, bool multi) {
    auto& f = b.templ(name);
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.metric = api::VectorMetric::L2;
    if (multi) f.multi = api::FieldDef::MultiMode::DEFAULT;
  };
  vector("_v", false);
  vector("_vs", true);
  b.set(h.collection());
  // Coordinates repeat every 7 docs so ties cross range boundaries.
  auto add = [&](int i) {
    float x = (float)(i % 7);
    const char* keep = i % 10 < 8 ? "most" : "few";
    const char* half = i % 2 ? "odd" : "even";
    std::string many = std::to_string(i % 40);
    if (i % 3 == 0) {
      h.index(flatdoc("id", std::to_string(i), "dense_v", std::vector<float>{x, 1, 0, 0},
                      "sparse_v", std::vector<float>{x, 0, 1, 0},
                      "multi_vs", std::vector<std::vector<float>>{{x, 0, 0, 0}}, "keep_s", keep, "half_s", half,
                      "many_s", many));
    } else {
      h.index(flatdoc("id", std::to_string(i), "dense_v", std::vector<float>{x, 1, 0, 0},
                      "multi_vs", std::vector<std::vector<float>>{{x, 0, 0, 0}, {x + 3, 0, 0, 0}, {x, 2, 0, 0}},
                      "keep_s", keep, "half_s", half, "many_s", many));
    }
  };
  for (int i = 0; i < 150; i++) add(i);
  h.commit();
  for (int i = 150; i < 260; i++) add(i);
  h.commit();
  h.deleteByIds({"4", "11", "155"}, UpdateMessage::COMMIT);

  // Groups by many_s keep k 6 of up to 40 groups, close to the 8 value
  // ranges, so each range offers nearly its whole top to the fold.
  auto run = [&](std::string_view field, const char* filter, const char* value, const char* groups, int32_t maxParallel) {
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, field, {1.25f, 0, 0, 0}, groups && std::string_view(groups) == "many_s" ? 6 : 10, 0, 0, /*exact=*/true);
    if (filter) addMatchFilter(cur, filter, value);
    api::Collapse collapse;
    std::array<std::string_view, 1> fields{groups ? groups : ""};
    if (groups) {
      std::get<api::KnnQuery>(cur.rawQuery().kind).unit = "groups";
      collapse.field = fields;
      std::get<api::TopDocs>(cur.rawOp().kind).collapse = &collapse;
    }
    req->execute(maxParallel);
    EXPECT_OK(req);
    return std::pair{resultIds(*req), resultScores(*req)};
  };
  using Filter = std::pair<const char*, const char*>;
  int64_t rangesBefore = KnnQuery::flatRangeUnitsForTests.load();
  // -1 never walks a filter's members, INFINITY always does.
  for (double walk : {-1.0, 0.6, (double)INFINITY}) {
    KnnQuery::tuning.flatDomainDensityThreshold = walk;
    for (std::string_view field : {"dense_v", "sparse_v", "multi_vs"}) {
      for (auto [filter, value] : {Filter{nullptr, nullptr}, Filter{"keep_s", "most"}, Filter{"half_s", "odd"}}) {
        for (const char* groups : {(const char*)nullptr, "half_s", "many_s"}) {
          SCOPED_TRACE(::testing::Message() << field << " filter=" << (filter ? filter : "none")
                       << " groups=" << (groups ? groups : "none") << " walk=" << walk);
          KnnQuery::flatScanTaskGrainValues = (int64_t)1 << 40;
          auto whole = run(field, filter, value, groups, 1);
          size_t expected = !groups ? 10u : std::string_view(groups) == "many_s" ? 6u
              : filter && std::string_view(filter) == "half_s" ? 1u : 2u;
          EXPECT_EQ(whole.first.size(), expected);
          EXPECT_EQ(rangesBefore, KnnQuery::flatRangeUnitsForTests.load());
          KnnQuery::flatScanTaskGrainValues = 8;
          int64_t published = KnnQuery::parallelScanRoundsForTests.load();
          for (int32_t maxParallel : {1, 0, -1}) {
            rangesBefore = KnnQuery::flatRangeUnitsForTests.load();
            EXPECT_EQ(whole, run(field, filter, value, groups, maxParallel)) << maxParallel;
            // Every shape split, the walk, multi-valued and grouped ones too.
            EXPECT_GT(KnnQuery::flatRangeUnitsForTests.load(), rangesBefore) << maxParallel;
          }
          rangesBefore = KnnQuery::flatRangeUnitsForTests.load();
          EXPECT_GT(KnnQuery::parallelScanRoundsForTests.load(), published);
        }
      }
    }
  }
  // A range that starts while another holds its segment's top scans into a
  // top of its own, below the floor the shared top last had, which is folded
  // in later. Parallel runs repeat until both happened.
  KnnQuery::tuning.flatDomainDensityThreshold = -1;
  for (const char* groups : {(const char*)nullptr, "many_s"}) {
    SCOPED_TRACE(groups ? groups : "none");
    KnnQuery::flatScanTaskGrainValues = (int64_t)1 << 40;
    auto whole = run("dense_v", nullptr, nullptr, groups, 1);
    KnnQuery::flatScanTaskGrainValues = 8;
    int64_t folds = KnnQuery::flatRangeFoldsForTests.load(), skips = KnnQuery::flatRangeFloorSkipsForTests.load();
    for (int i = 0; i < 200 && (KnnQuery::flatRangeFoldsForTests.load() == folds
                                || KnnQuery::flatRangeFloorSkipsForTests.load() == skips); i++) {
      EXPECT_EQ(whole, run("dense_v", nullptr, nullptr, groups, -1));
    }
    EXPECT_GT(KnnQuery::flatRangeFoldsForTests.load(), folds);
    EXPECT_GT(KnnQuery::flatRangeFloorSkipsForTests.load(), skips);
  }
}

// A boolean filter around a kNN clause is materialized per segment during
// prepare, concurrently for a request that publishes every task; the result
// must match the serial run.
TEST_F(KnnQueryTest, booleanFilterDomainsParallelMatchesSerial) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, std::nullopt, 4);
  for (int seg = 0; seg < 4; seg++) {
    for (int i = 0; i < 20; i++) {
      int n = seg * 20 + i;
      h.index(flatdoc("id", std::to_string(n), "foo_w", n == 39 ? "apple banana" : n % 3 == 0 ? "apple" : "pear",
                      "embedding_v", std::vector<float>{(float)n, 0.0f, 0.0f, 0.0f}));
    }
    h.commit();
  }
  h.deleteByIds(std::vector<std::string>{"21", "42"}, UpdateMessage::COMMIT);
  ASSERT_EQ(4u, h.getIndexWriter()->snapshots.readers.getReader()->segments().size());

  auto run = [&](bool parallel) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.getScores().limit(10).countLimit().fields({"id"});
    cur.rawQuery() = qb::boolean(cur.mr(),
        /*required=*/{qb::knn(cur.mr(), "embedding_v", {40.2f, 0.0f, 0.0f, 0.0f}, 6)},
        /*optional=*/{}, /*prohibited=*/{qb::match(cur.mr(), "foo_w", "banana")},
        /*filter=*/{qb::match(cur.mr(), "foo_w", "apple")});
    req->execute(parallel);
    auto out = std::make_pair(resultIds(*req), resultScores(*req));
    req->done();
    return out;
  };
  auto serial = run(false);
  auto parallel = run(true);
  ASSERT_EQ(serial.first.size(), 6u);
  EXPECT_EQ(serial.first, parallel.first);
  EXPECT_EQ(serial.second, parallel.second);
  for (const auto& id : serial.first) {
    EXPECT_EQ(std::stoi(id) % 3, 0) << id;
    EXPECT_NE("39", id);
  }
}

// The rank ranges of a split flat scan fold into the segment's top k: with k
// equal to the range size every range returns all its vectors, and the round
// must still hold about k exact hits (interval units, host records), not one
// per vector of the segment.
TEST_F(KnnQueryTest, splitExactScanKeepsTopKPerSegment) {
  constexpr int dims = 8;
  constexpr int docs = 16384;
  constexpr int k = 32;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, std::nullopt, dims);
  uint32_t state = 7;
  auto next = [&] { state = state * 1664525u + 1013904223u; return (float)(state >> 8) / (float)(1u << 24); };
  std::vector<float> queryVec(dims);
  for (auto& v : queryVec) v = next();
  for (int i = 0; i < docs; i++) {
    std::vector<float> vec(dims);
    for (auto& v : vec) v = next();
    h.index(flatdoc("id", std::to_string(i), "embedding_v", vec));
  }
  h.commit({"*"});
  ASSERT_EQ(h.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 1u);

  struct Run { std::vector<std::string> ids; size_t peak = 0; bool split = false; };
  auto run = [&] {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, "embedding_v", queryVec, k, 0, 0, /*exact=*/true, 0.0f);
    cur.limit(-1);  // all k hits, not the default page
    int64_t scans = KnnQuery::parallelScanRoundsForTests.load();
    req->execute(-1);  // publishes every range, so a split shows in the counter
    Run out{resultIds(*req), req->memoryTracker.peak(), KnnQuery::parallelScanRoundsForTests.load() > scans};
    req->done();
    return out;
  };
  SearchOverridesGuard saved(KnnQuery::scanTaskGrainVectors, KnnQuery::flatScanTaskGrainValues,
                             KnnQuery::tuning.scanWindowBytes);
  KnnQuery::scanTaskGrainVectors = std::numeric_limits<int64_t>::max() / 4;
  KnnQuery::flatScanTaskGrainValues = std::numeric_limits<int64_t>::max() / 4;
  Run whole = run();
  ASSERT_EQ(whole.ids.size(), (size_t)k);

  // docs / k ranges of k vectors; a deferred column aligns boundaries to its
  // scan window, so make the window one range.
  KnnQuery::scanTaskGrainVectors = k;
  KnnQuery::flatScanTaskGrainValues = 1;
  KnnQuery::tuning.scanWindowBytes = (int64_t)dims * (int64_t)sizeof(float) * k;
  Run split = run();
  ASSERT_TRUE(split.split);
  EXPECT_EQ(whole.ids, split.ids);
  // Before the fold: 2.3 MB for 16384 hits against 4.7 KB whole.
  EXPECT_LE(split.peak, 2 * whole.peak + (128u << 10)) << "whole " << whole.peak << " split " << split.peak;
}

// Unfiltered queries on a segment with deletes use the rank-space liveness
// bitmap as their eligibility set, built once per liveDocs generation and
// cached on LiveDocs: a second query must not rebuild it, and a commit
// with new deletes must.  Results stay correct against the exact contract in
// both generations (the bitmap IS the eligibility filtering here - a stale
// or mis-keyed cache would surface deleted docs).
TEST_F(KnnQueryTest, ivfDeletesUseCachedRankLiveBitmap) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "d" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(reader->segments().size(), 1u);
    ASSERT_NE(reader->segments()[0].getAuxReader("vec.embedding_v"), nullptr)
        << "segment fell back to flat (below IVF training floor)";
  }
  std::vector<std::string> dels{"d40"};
  h.deleteByIds(dels, UpdateMessage::COMMIT);

  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(reader->segments().size(), 1u);
    ASSERT_NE(reader->segments()[0].liveDocs(), nullptr) << "delete did not produce liveDocs";
    ASSERT_NE(reader->segments()[0].getAuxReader("vec.embedding_v"), nullptr)
        << "IVF overlay missing after delete commit";
  }

  auto runAndCheck = [&](const std::string& deletedId) {
    auto* req = makeKnnReq(*luxirNode, "embedding_v", {40.3f, 0.0f, 0.0f, 0.0f}, 5,
                           /*nprobe=*/0, /*refineCandidates=*/200,
                           /*exact=*/false, /*minScanFraction=*/1.0f);
    req->execute();
    auto ids = resultIds(*req);
    req->done();
    auto* exact = makeKnnReq(*luxirNode, "embedding_v", {40.3f, 0.0f, 0.0f, 0.0f}, 5,
                             /*nprobe=*/0, /*refineCandidates=*/200, /*exact=*/true);
    exact->execute();
    auto exactIds = resultIds(*exact);
    exact->done();
    EXPECT_EQ(ids, exactIds);
    for (const auto& id : ids) EXPECT_NE(id, deletedId);
  };

  int64_t builds0 = KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  runAndCheck("d40");
  int64_t builds1 = KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  EXPECT_EQ(builds1, builds0 + 1) << "first query builds the bitmap";
  runAndCheck("d40");
  int64_t builds2 = KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  EXPECT_EQ(builds2, builds1) << "second query must reuse the cached bitmap";

  std::vector<std::string> dels2{"d41"};
  h.deleteByIds(dels2, UpdateMessage::COMMIT);
  runAndCheck("d41");
  int64_t builds3 = KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  EXPECT_EQ(builds3, builds2 + 1) << "new liveGen must rebuild the bitmap";
}

TEST_F(KnnQueryTest, rankLiveBitmapIsChargedToLiveDocsMemory) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 4096; i++)
    h.index(flatdoc("id", std::to_string(i), "emb_vs", std::vector<std::vector<float>>{
        {(float)i + 1, 0, 0, 0}, {(float)i + 1.5f, 0, 0, 0}}));
  h.commit({"*"});
  h.deleteByIds({"40"}, UpdateMessage::COMMIT);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto before = liveDocsMemory.views.bytes.load();
  auto builds = KnnQuery::rankLiveBitmapBuildsForTests.load();
  auto* req = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 3);
  req->execute();
  ASSERT_OK(req);
  req->done();
  ASSERT_EQ(builds + 1, KnnQuery::rankLiveBitmapBuildsForTests.load());
  // The 8192-vector rank bitmap owns 1024 bytes, charged as a live view.
  auto charged = liveDocsMemory.views.bytes.load() - before;
  EXPECT_GE(charged, 1024u);
  EXPECT_LT(charged, 2048u);
}

TEST_F(KnnQueryTest, deleteCommitReleasesSupersededLiveDocs) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "d" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});
  h.deleteByIds({"d40"}, UpdateMessage::COMMIT);

  // Build and cache the rank-live bitmap, which borrows the live docs bits.
  auto* req = makeKnnReq(*luxirNode, "embedding_v", {40.3f, 0.0f, 0.0f, 0.0f}, 5,
                         /*nprobe=*/0, /*refineCandidates=*/200,
                         /*exact=*/false, /*minScanFraction=*/1.0f);
  req->execute();
  req->done();

  std::weak_ptr<LiveDocs> superseded;
  std::shared_ptr<AuxReader> aux;
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(reader->segments().size(), 1u);
    superseded = reader->segments()[0].liveDocsShared();
    aux = reader->segments()[0].getAuxReader("vec.embedding_v");
    ASSERT_NE(aux, nullptr);
  }
  ASSERT_FALSE(superseded.expired());

  // A delete commit replaces the live docs but reuses the vector aux reader.
  h.deleteByIds({"d41"}, UpdateMessage::COMMIT);
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(reader->segments().size(), 1u);
    EXPECT_EQ(aux.get(), reader->segments()[0].getAuxReader("vec.embedding_v").get());
    EXPECT_NE(reader->segments()[0].liveDocsShared(), superseded.lock());
  }
  EXPECT_TRUE(superseded.expired())
      << "the cached rank-live bitmap pins the previous live docs";
}

TEST_F(KnnQueryTest, unchangedLiveDocsKeepSparseRankBitmapAcrossReopen) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  h.getIndexWriter()->setMergeFactor(100);
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  // PQ needs at least 39 * 4 vectors even with the test training floor.
  for (int i = 0; i < 320; i++) {
    auto doc = flatdoc("id", "d" + std::to_string(i));
    if (i % 2 == 0) doc.emplace_back("embedding_v", std::vector<float>{(float)i, 0, 0, 0});
    h.index(doc);
  }
  h.commit({"*"});
  h.deleteByIds({"d40"}, UpdateMessage::COMMIT);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  ASSERT_NE(nullptr, reader->segments()[0].getAuxReader("vec.embedding_v"));
  auto live = reader->segments()[0].liveDocsShared();
  reader.reset();
  ASSERT_NE(live, nullptr);

  auto run = [&] {
    auto* req = makeKnnReq(*luxirNode, "embedding_v", {40.3f, 0, 0, 0}, 5,
                           /*nprobe=*/0, /*refineCandidates=*/200,
                           /*exact=*/false, /*minScanFraction=*/1.0f);
    req->execute();
    auto ids = resultIds(*req);
    EXPECT_EQ(5u, ids.size());
    for (const auto& id : ids) EXPECT_NE("d40", id);
    req->done();
    return KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  };
  auto before = KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  EXPECT_EQ(before + 1, run());

  // A new physical core with another segment must reuse the old segment's fold.
  h.index(flatdoc("id", "extra"));
  h.commit();
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(2u, reader->segments().size());
    ASSERT_EQ(live, reader->segments()[0].liveDocsShared());
  }
  EXPECT_EQ(before + 1, run());

  h.deleteByIds({"d42"}, UpdateMessage::COMMIT);
  EXPECT_NE(live, h.getIndexWriter()->snapshots.readers.getReader()->segments()[0].liveDocsShared());
  EXPECT_EQ(before + 2, run());
}

// Filtered query on an IVF segment with deletes: the domain is filter
// intersect liveDocs (NOT the liveDocs docset itself), so eligibility goes
// through the resolve-based selector while the allocator's live accounting
// reads the cached bitmap.  Per the live-filtered domain contract the
// engines never re-check liveDocs - a violation would surface the deleted
// doc here.
TEST_F(KnnQueryTest, ivfFilteredQueryWithDeletesMatchesExact) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", "d" + std::to_string(i),
                    "color_s", (i % 2 == 0) ? "red" : "blue",
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_NE(reader->segments()[0].getAuxReader("vec.embedding_v"), nullptr)
        << "segment fell back to flat (below IVF training floor)";
  }
  // d40 is red and nearest the query; deleting it must remove it even
  // though it passes the filter.
  std::vector<std::string> dels{"d40"};
  h.deleteByIds(dels, UpdateMessage::COMMIT);

  auto makeFiltered = [&](bool exact) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, "embedding_v", {40.3f, 0.0f, 0.0f, 0.0f}, 5,
              /*nprobe=*/0, /*refineCandidates=*/200,
              exact, exact ? 0.0f : 1.0f);
    addMatchFilter(cur, "color_s", "red");
    return req;
  };

  auto* req = makeFiltered(false);
  req->execute();
  auto ids = resultIds(*req);
  req->done();

  auto* exact = makeFiltered(true);
  exact->execute();
  auto exactIds = resultIds(*exact);
  exact->done();

  ASSERT_EQ(ids.size(), 5u);
  EXPECT_EQ(ids, exactIds);
  EXPECT_EQ(ids[0], "d42");  // nearest red after d40's deletion
  for (const auto& id : ids) {
    EXPECT_NE(id, "d40") << "deleted doc must not appear despite passing the filter";
    EXPECT_NE(id, "d41") << "blue doc must not pass the red filter";
  }
}

TEST_F(KnnQueryTest, filterCacheMatchesUncachedExactAndIvfWithDeletes) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  FilterCacheConfig cacheConfig;
  cacheConfig.maxBytes = 4 * 1024 * 1024;
  cacheConfig.minSegmentDocs = 0;
  h.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(cacheConfig);
  for (int i = 0; i < 160; i++) {
    h.index(flatdoc(
        "id", "d" + std::to_string(i),
        "embedding_v",
        std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});
  std::vector<std::string> deletes{"d40"};
  h.deleteByIds(deletes, UpdateMessage::COMMIT);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_NE(reader->segments()[0].liveDocs(), nullptr);
  ASSERT_NE(reader->segments()[0].getAuxReader("vec.embedding_v"), nullptr);
  auto cache = h.getIndexWriter()->snapshots.readers.filterCache;

  auto run = [&](bool exact) {
    auto* req = makeKnnFilterReq(
        *luxirNode, "embedding_v", {40.3f, 0.0f, 0.0f, 0.0f}, 5,
        /*nprobe=*/0, /*refineCandidates=*/200, exact,
        exact ? 0.0f : 1.0f);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    auto ids = resultIds(*req);
    std::sort(ids.begin(), ids.end());
    req->done();
    return ids;
  };

  for (bool exact : {true, false}) {
    auto uncached = run(exact);
    auto beforeBuild = cache->counters();
    EXPECT_EQ(uncached, run(exact));
    auto built = cache->counters();
    EXPECT_GT(built.builds, beforeBuild.builds);
    EXPECT_EQ(uncached, run(exact));
    EXPECT_GT(cache->counters().readerStableHits,
              built.readerStableHits);
    EXPECT_EQ(uncached.end(),
              std::find(uncached.begin(), uncached.end(), "d40"));
  }
}

TEST_F(KnnQueryTest, wholeReaderCountAndFieldSortSkipAnnPrepare) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  FilterCacheConfig cacheConfig;
  cacheConfig.maxBytes = 4 * 1024 * 1024;
  cacheConfig.minSegmentDocs = 0;
  cacheConfig.admissionThreshold = 1;
  auto cache = std::make_shared<FilterCache>(cacheConfig);
  h.getIndexWriter()->snapshots.readers.filterCache = cache;
  for (int32_t i = 0; i < 64; i++) {
    h.index(flatdoc(
        "id", "d" + std::to_string(i), "rank_i", (int64_t)(64 - i),
        "group_s", (i & 1) == 0 ? "keep" : "drop",
        "embedding_v", std::vector<float>{(float)i, 0.0f}));
  }
  h.commit({"*"});

  auto runCount = [&](std::span<const float> vector, int32_t k,
                      bool foldedFilter) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q").countLimit().limit(0);
    cur.rawQuery() = qb::knn(cur.mr(), "embedding_v", vector, k, 0,
                             /*exact=*/true);
    if (foldedFilter) addMatchFilter(cur, "group_s", "keep");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    int64_t count = req->getMatchCount("q");
    req->done();
    return count;
  };
  auto runFieldSort = [&](std::span<const float> vector, int32_t k) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main")
                    .topDocs("q").fields({"id"}).countLimit().limit(4);
    cur.rawQuery() = qb::knn(cur.mr(), "embedding_v", vector, k, 0,
                             /*exact=*/true);
    qb::sort(cur, "rank_i", qb::ASC);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    auto ids = resultIds(*req);
    int64_t count = req->getMatchCount("q");
    req->done();
    return std::pair(count, std::move(ids));
  };

  std::array<float, 2> countVector{0.0f, 0.0f};
  std::array<float, 2> sortVector{0.25f, 0.0f};
  int64_t prepareStart = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  int64_t uncachedCount;
  std::pair<int64_t, std::vector<std::string>> uncachedSort;
  {
    WholeMembershipPlanGuard guard(true);
    uncachedCount = runCount(countVector, 7, false);
    uncachedSort = runFieldSort(sortVector, 8);
  }
  ASSERT_EQ(7, uncachedCount);
  ASSERT_EQ(8, uncachedSort.first);
  ASSERT_EQ((std::vector<std::string>{"d7", "d6", "d5", "d4"}),
            uncachedSort.second);
  ASSERT_EQ(prepareStart + 2,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));

  auto beforeCountBuild = cache->counters();
  EXPECT_EQ(uncachedCount, runCount(countVector, 7, false));
  auto countBuilt = cache->counters();
  EXPECT_EQ(beforeCountBuild.builds + 1, countBuilt.builds);
  int64_t afterCountBuild = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  EXPECT_EQ(uncachedCount, runCount(countVector, 7, false));
  EXPECT_EQ(afterCountBuild,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));
  EXPECT_EQ(countBuilt.readerStableHits + 1,
            cache->counters().readerStableHits);

  auto beforeSortBuild = cache->counters();
  EXPECT_EQ(uncachedSort, runFieldSort(sortVector, 8));
  auto sortBuilt = cache->counters();
  EXPECT_EQ(beforeSortBuild.builds + 1, sortBuilt.builds);
  int64_t afterSortBuild = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  EXPECT_EQ(uncachedSort, runFieldSort(sortVector, 8));
  EXPECT_EQ(afterSortBuild,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));
  EXPECT_EQ(sortBuilt.readerStableHits + 1,
            cache->counters().readerStableHits);

  std::array<float, 2> foldedVector{1.0f, 0.0f};
  EXPECT_EQ(5, runCount(foldedVector, 5, true));
  auto foldedBuilt = cache->counters();
  int64_t afterFoldedBuild = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  EXPECT_EQ(5, runCount(foldedVector, 5, true));
  EXPECT_EQ(afterFoldedBuild,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));
  EXPECT_EQ(foldedBuilt.readerStableHits + 1,
            cache->counters().readerStableHits);

  auto beforeScored = cache->counters();
  int64_t scoredPrepareStart = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  for (int repeat = 0; repeat < 3; repeat++) {
    auto* req = makeKnnReq(
        *luxirNode, "embedding_v", {31.0f, 0.0f}, 6,
        /*nprobe=*/0, /*refineCandidates=*/0, /*exact=*/true);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    EXPECT_EQ(6u, resultIds(*req).size());
    req->done();
  }
  auto afterScored = cache->counters();
  EXPECT_EQ(scoredPrepareStart + 3,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));
  EXPECT_EQ(beforeScored.admissions, afterScored.admissions);
  EXPECT_EQ(beforeScored.builds, afterScored.builds);
  EXPECT_EQ(beforeScored.readerStableHits, afterScored.readerStableHits);
  ASSERT_NO_THROW(cache->validateForTest());
}

TEST_F(KnnQueryTest, wholeReaderRefreshAndDeleteOnlyRefreshRebuild) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  FilterCacheConfig cacheConfig;
  cacheConfig.maxBytes = 4 * 1024 * 1024;
  cacheConfig.minSegmentDocs = 0;
  cacheConfig.admissionThreshold = 1;
  auto cache = std::make_shared<FilterCache>(cacheConfig);
  h.getIndexWriter()->snapshots.readers.filterCache = cache;
  for (int32_t i = 0; i < 32; i++) {
    h.index(flatdoc(
        "id", "d" + std::to_string(i), "rank_i", (int64_t)i,
        "embedding_v", std::vector<float>{(float)i, 0.0f}));
  }
  h.commit({"*"});
  std::array<float, 2> queryVector{0.0f, 0.0f};

  auto run = [&]() {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main")
                    .topDocs("q").fields({"id"}).countLimit().limit(6);
    cur.rawQuery() = qb::knn(cur.mr(), "embedding_v", queryVector, 6, 0,
                             /*exact=*/true);
    qb::sort(cur, "rank_i", qb::ASC);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    auto result = resultIds(*req);
    req->done();
    return result;
  };

  EXPECT_EQ((std::vector<std::string>{"d0", "d1", "d2", "d3", "d4", "d5"}),
            run());
  int64_t initialPrepare = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  EXPECT_EQ((std::vector<std::string>{"d0", "d1", "d2", "d3", "d4", "d5"}),
            run());
  EXPECT_EQ(initialPrepare,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));
  auto firstReader = h.getIndexWriter()->snapshots.readers.getReader();

  h.index(flatdoc("id", "far", "rank_i", (int64_t)100,
                  "embedding_v", std::vector<float>{100.0f, 0.0f}));
  h.commit({"*"});
  auto secondReader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_GT(secondReader->commitTime(), firstReader->commitTime());
  auto beforeRefreshBuild = cache->counters();
  EXPECT_EQ((std::vector<std::string>{"d0", "d1", "d2", "d3", "d4", "d5"}),
            run());
  EXPECT_EQ(beforeRefreshBuild.readerStableRefreshes + 1,
            cache->counters().readerStableRefreshes);
  // Repay this reader's production before testing a second refresh.
  EXPECT_EQ((std::vector<std::string>{"d0", "d1", "d2", "d3", "d4", "d5"}),
            run());

  std::vector<std::string> deletes{"d0"};
  h.deleteByIds(deletes, UpdateMessage::COMMIT);
  auto thirdReader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_GT(thirdReader->commitTime(), secondReader->commitTime());
  auto beforeDeleteBuild = cache->counters();
  EXPECT_EQ((std::vector<std::string>{"d1", "d2", "d3", "d4", "d5", "d6"}),
            run());
  EXPECT_EQ(beforeDeleteBuild.readerStableRefreshes + 1,
            cache->counters().readerStableRefreshes);
  int64_t deleteBuildPrepare = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  EXPECT_EQ((std::vector<std::string>{"d1", "d2", "d3", "d4", "d5", "d6"}),
            run());
  EXPECT_EQ(deleteBuildPrepare,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));
  EXPECT_GE(cache->counters().readerStableRetires, 2u);
  ASSERT_NO_THROW(cache->validateForTest());
}

TEST_F(KnnQueryTest, fusionFieldSortDoesNotSightWholeReaderCache) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  FilterCacheConfig cacheConfig;
  cacheConfig.maxBytes = 4 * 1024 * 1024;
  cacheConfig.minSegmentDocs = 0;
  cacheConfig.admissionThreshold = 1;
  auto cache = std::make_shared<FilterCache>(cacheConfig);
  h.getIndexWriter()->snapshots.readers.filterCache = cache;
  for (int32_t i = 0; i < 16; i++) {
    h.index(flatdoc(
        "id", "d" + std::to_string(i), "rank_i", (int64_t)(16 - i),
        "embedding_v", std::vector<float>{(float)i, 0.0f}));
  }
  h.commit({"*"});

  auto run = [&]() {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    req->collection("main");
    auto& fusion = req->topDocs("f").rawOp().kind.emplace<api::Fusion>();
    fusion.limit = 4;
    fusion.count_limit = -1;
    fusion.method.emplace<api::RrfFusion>().k = 60;
    auto* fields = build::allocArray(fusion.fields, 1, req->mr);
    fields[0] = build::arenaStr(req->mr, "id");

    using Pair = std::pair<std::string_view, api::TopDocs>;
    auto* sources = (Pair*) req->mr.allocate(sizeof(Pair), alignof(Pair));
    std::uninitialized_value_construct_n(sources, 1);
    sources[0].first = build::arenaStr(req->mr, "vec");
    fusion.sources = api::map_view<std::string_view, api::TopDocs>(
        std::span<const Pair>(sources, 1));
    auto& source = sources[0].second;
    source.limit = 4;
    source.count_limit = -1;
    auto* query = (api::Query*) req->mr.allocate(
        sizeof(api::Query), alignof(api::Query));
    new (query) api::Query(qb::knn(
        req->mr, "embedding_v", {0.0f, 0.0f}, 6, 0,
        /*exact=*/true));
    source.query = query;
    auto* sorts = build::allocArray(source.sort, 1, req->mr);
    sorts[0].expr = build::arenaStr(req->mr, "rank_i");
    sorts[0].dir = api::SortSpec_::SortDir::ASC;

    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    auto ids = resultIds(*req, "f");
    req->done();
    return ids;
  };

  int64_t prepares = KnnQuery::prepareCallsForTests.load(
      std::memory_order_relaxed);
  for (int repeat = 0; repeat < 3; repeat++) {
    EXPECT_EQ((std::vector<std::string>{"d5", "d4", "d3", "d2"}),
              run());
  }
  EXPECT_EQ(prepares + 3,
            KnnQuery::prepareCallsForTests.load(std::memory_order_relaxed));
  EXPECT_EQ(0u, cache->counters().admissions);
  EXPECT_EQ(0u, cache->counters().buildAttempts);
  EXPECT_EQ(0u, cache->entryCountForTest());
}

TEST_F(KnnQueryTest, uncachedApproximateMembershipIsDeterministic) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  h.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.maxBytes = 0});
  for (int i = 0; i < 160; i++) {
    h.index(flatdoc(
        "id", "d" + std::to_string(i),
        "embedding_v",
        std::vector<float>{(float)i, (float)(i % 7), 0.0f, 0.0f}));
  }
  h.commit({"*"});
  std::vector<std::string> deletes{"d40"};
  h.deleteByIds(deletes, UpdateMessage::COMMIT);
  auto pinned = h.getIndexWriter()->snapshots.readers.getReader();

  std::vector<std::string> expected;
  for (int repeat = 0; repeat < 5; repeat++) {
    auto* req = makeKnnFilterReq(
        *luxirNode, "embedding_v", {40.3f, 0.0f, 0.0f, 0.0f}, 8,
        /*nprobe=*/1, /*refineCandidates=*/40, /*exact=*/false);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    auto ids = resultIds(*req);
    std::sort(ids.begin(), ids.end());
    req->done();
    if (repeat == 0) expected = ids;
    EXPECT_EQ(expected, ids);
    EXPECT_EQ(pinned->commitTime(),
              h.getIndexWriter()->snapshots.readers.getReader()->commitTime());
  }
}

TEST_F(KnnQueryTest, selectiveFilterPreparedSkipMatchesCollectorRecheck) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  for (int i = 0; i < 160; i++) {
    bool keep = (i % 5) == 0;
    h.index(flatdoc("id", "d" + std::to_string(i),
                    "keep_s", keep ? "yes" : "no",
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});

  auto makeReq = [&](bool wrapInBoolean) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.getScores().countLimit().fields({"id"});
    auto knn = [&] {
      return qb::knn(cur.mr(), "embedding_v", {42.2f, 0.0f, 0.0f, 0.0f}, /*k=*/6,
                     /*nprobe=*/4, /*exact=*/false, /*refineCandidates=*/160);
    };
    cur.rawQuery() = wrapInBoolean ? qb::boolean(cur.mr(), /*required=*/{knn()}) : knn();
    addMatchFilter(cur, "keep_s", "yes");
    return req;
  };

  auto* skip = makeReq(false);
  skip->execute();
  ASSERT_OK(skip);
  auto skipIds = resultIds(*skip);
  auto skipScores = resultScores(*skip);

  // Folding gives the Boolean root an internal materialized filter domain,
  // so it advertises that its prepared output is already a subset. Keep the
  // comparison arm genuinely different: the passive filter builds the outer
  // domain, while the filter-free Boolean wrapper does not advertise subset
  // membership and the collector rechecks that domain.
  auto* recheck = makeReq(true);
  {
    TopDocsFilterFoldGuard passive(/*disabled=*/true);
    recheck->execute();
  }
  ASSERT_OK(recheck);
  auto recheckIds = resultIds(*recheck);
  auto recheckScores = resultScores(*recheck);

  ASSERT_EQ(skipIds.size(), 6u);
  EXPECT_EQ(skipIds, recheckIds);
  ASSERT_EQ(skipScores.size(), recheckScores.size());
  for (size_t i = 0; i < skipScores.size(); i++) {
    EXPECT_EQ(std::bit_cast<uint32_t>(skipScores[i]),
              std::bit_cast<uint32_t>(recheckScores[i])) << "i=" << i;
  }
  for (const auto& id : skipIds) {
    ASSERT_GE(id.size(), 2u);
    int doc = std::stoi(id.substr(1));
    EXPECT_EQ(doc % 5, 0) << id;
  }

  skip->done();
  recheck->done();
}

// A NaN/Inf query vector is rejected loudly: NaN scores would break the
// strict-total-order contract the bounded candidate cuts and result sorts
// rely on.
TEST_F(KnnQueryTest, nanQueryVectorReturnsErrorResponse) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{1, 0, 0}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v",
                         {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f}, 1);
  {
    ExpectLog quiet("Search request rejected");
    req->execute();
  }
  EXPECT_EQ(req->getMatchCount(), 0);
  ASSERT_EQ(req->responses.size(), 1u);
  EXPECT_NE(req->errorMsg().find("finite"), std::string::npos);
  req->done();
}

// The maxKnnCandidates host cap is a heuristic; exact is a contract and must
// not be silently truncated by it. Flat-only routing has the same contract.
TEST_F(KnnQueryTest, exactIgnoresMaxKnnCandidatesCap) {
  MaxKnnCandidatesGuard guard(2);

  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);
  for (int i = 0; i < 10; i++) {
    h.index(flatdoc("id", "doc" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});

  auto* capped = makeKnnReq(*luxirNode, "embedding_v", {0, 0, 0, 0}, 5);
  capped->execute();
  EXPECT_EQ(capped->getMatchCount(), 5) << "all-exact routing ignores the bounded cap";
  capped->done();

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {0, 0, 0, 0}, 5,
                         /*nprobe=*/0, /*refineCandidates=*/0, /*exact=*/true);
  req->execute();
  EXPECT_EQ(req->getMatchCount(), 5) << "exact fulfills k despite the host cap";
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 5u);
  for (int i = 0; i < 5; i++) {
    EXPECT_EQ(ids[(size_t)i], "doc" + std::to_string(i));
  }
  req->done();
}

TEST_F(KnnQueryTest, ivfPqMultiValuedUsesReverseMapAndCollapse) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{0, 0, 0, 0}, {0.01f, 0, 0, 0}}));
  h.index(flatdoc("id", std::string("g")));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0, 0}}));
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{2, 0, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{3, 0, 0, 0}}));
  for (int i = 0; i < 155; i++) {
    float x = 50.0f + (float)i;
    h.index(flatdoc("id", "f" + std::to_string(i), "emb_vs",
                    std::vector<std::vector<float>>{{
                        x, (float)(i % 7) * 0.1f, (float)(i % 13) * 0.05f, 0.25f}}));
  }
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 3,
                         /*nprobe=*/4, /*refineCandidates=*/192);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 3);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "a");
  EXPECT_EQ(ids[1], "b");
  EXPECT_EQ(ids[2], "c");
  for (const auto& id : ids) {
    EXPECT_NE(id, "g");
  }

  req->done();
}

// Multi-valued IVF segment under deletes: the cached rank-live bitmap is
// built by walking DELETED docs and must clear every rank a deleted doc
// owns (via the forward start/end-rank map).  Deleting the top doc "a"
// (two vectors - both ranks must drop) and the no-vector doc "g" (the
// deleted-doc-without-field skip) must leave the survivors matching exact.
TEST_F(KnnQueryTest, ivfPqMultiValuedDeletesClearAllRanks) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);

  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{0, 0, 0, 0}, {0.01f, 0, 0, 0}}));
  h.index(flatdoc("id", std::string("g")));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0, 0}}));
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{2, 0, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{3, 0, 0, 0}}));
  for (int i = 0; i < 155; i++) {
    float x = 50.0f + (float)i;
    h.index(flatdoc("id", "f" + std::to_string(i), "emb_vs",
                    std::vector<std::vector<float>>{{
                        x, (float)(i % 7) * 0.1f, (float)(i % 13) * 0.05f, 0.25f}}));
  }
  h.commit({"*"});
  {
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(reader->segments().size(), 1u);
    auto* aux = (VectorAuxReader*)reader->segments()[0].getAuxReader("vec.emb_vs").get();
    ASSERT_NE(aux, nullptr);
    auto* pq = dynamic_cast<faiss::IndexIVFPQ*>(aux->getFaissIndex());
    ASSERT_NE(pq, nullptr);
    EXPECT_TRUE(pq->by_residual);
    EXPECT_EQ(pq->use_precomputed_table, VectorAuxReader::usePrecomputedTable(
        pq->metric_type, pq->by_residual, pq->nlist, pq->pq.M, pq->pq.ksub, pq->ntotal, pq->d) ? 1 : -1);
  }

  std::vector<std::string> dels{"a", "g"};
  h.deleteByIds(dels, UpdateMessage::COMMIT);

  int64_t builds0 = KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  auto* req = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 3,
                         /*nprobe=*/0, /*refineCandidates=*/200,
                         /*exact=*/false, /*minScanFraction=*/1.0f);
  req->execute();
  auto ids = resultIds(*req);
  req->done();
  int64_t walks = KnnQuery::domainWalksForTests.load();
  for (int run = 0; run < 2; run++) {
    auto* again = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 3, 0, 200, false, 1.0f);
    again->execute();
    EXPECT_EQ(ids, resultIds(*again));
    again->done();
    EXPECT_EQ(walks, KnnQuery::domainWalksForTests.load());
  }
  auto* exact = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 3,
                           /*nprobe=*/0, /*refineCandidates=*/200, /*exact=*/true);
  exact->execute();
  auto exactIds = resultIds(*exact);
  exact->done();
  int64_t builds1 = KnnQuery::rankLiveBitmapBuildsForTests.load(std::memory_order_relaxed);
  EXPECT_EQ(builds1, builds0 + 1) << "one bitmap build across repeated IVF queries";

  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids, exactIds);
  EXPECT_EQ(ids[0], "b");
  EXPECT_EQ(ids[1], "c");
  EXPECT_EQ(ids[2], "d");
}

// Forces the widen loop past round 1 on an IVF segment so the seen-fold
// fires: the pooled-hit set becomes per-segment eligible bitmaps (seeded
// from the rank-live bitmap, so the deleted near-doc must STAY excluded on
// deepen rounds). The scanner probes these bitmaps so depth rounds return
// only fresh hits.  A 40-vector doc hogs the small first-round
// pool (refine_candidates=8 -> targetDocReq=8 docs, round 1 yields ~1);
// the loop must still surface the runner-up docs and match exact.
TEST_F(KnnQueryTest, ivfDeepenExcludesPooledAndDeleted) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  for (const auto& ann : {pqAnn(4, 2, 2), rabitqAnn(4), rabitqAnn(4, 4)}) {
    h.clear();
    installMultiVecSchema(h.collection(), api::VectorMetric::L2, ann, 4);

    std::vector<std::vector<float>> zvecs;
    for (int i = 0; i < 40; i++) {
      zvecs.push_back({(float)i * 0.001f, 0, 0, 0});
    }
    h.index(flatdoc("id", std::string("z"), "emb_vs", zvecs));
    h.index(flatdoc("id", std::string("b"), "emb_vs",
                    std::vector<std::vector<float>>{{1, 0, 0, 0}}));
    h.index(flatdoc("id", std::string("c"), "emb_vs",
                    std::vector<std::vector<float>>{{2, 0, 0, 0}}));
    h.index(flatdoc("id", std::string("d"), "emb_vs",
                    std::vector<std::vector<float>>{{3, 0, 0, 0}}));
    h.index(flatdoc("id", std::string("del"), "emb_vs",
                    std::vector<std::vector<float>>{{0.5f, 0, 0, 0}, {0.6f, 0, 0, 0}}));
    for (int i = 0; i < 155; i++) {
      float x = 50.0f + (float)i;
      h.index(flatdoc("id", "f" + std::to_string(i), "emb_vs",
                      std::vector<std::vector<float>>{{
                          x, (float)(i % 7) * 0.1f, (float)(i % 13) * 0.05f, 0.25f}}));
    }
    h.commit({"*"});
    {
      auto reader = h.getIndexWriter()->snapshots.readers.getReader();
      ASSERT_EQ(reader->segments().size(), 1u);
      ASSERT_NE(reader->segments()[0].getAuxReader("vec.emb_vs"), nullptr)
          << "segment fell back to flat (below IVF training floor)";
    }
    std::vector<std::string> dels{"del"};
    h.deleteByIds(dels, UpdateMessage::COMMIT);

    std::vector<RecordedVectorRound> rounds;
    EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
    KnnQuery::Stats stats;
    SearchOverridesGuard counters(KnnQuery::statsForTests);
    KnnQuery::statsForTests = &stats;
    int64_t folds0 = KnnQuery::seenFoldsForTests.load(std::memory_order_relaxed);
    int64_t stale0 = KnnQuery::staleHitsForTests.load(std::memory_order_relaxed);
    auto* req = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 4,
                           /*nprobe=*/0, /*refineCandidates=*/8,
                           /*exact=*/false, /*minScanFraction=*/1.0f);
    req->collection("main").profile();
    req->execute();
    ASSERT_OK(req);
    ASSERT_TRUE(req->responses.back()->proto.profile.has_value());
    const auto& ops = req->responses.back()->proto.profile->ops;
    ASSERT_EQ(1u, ops.size());
    ASSERT_EQ(1u, ops[0].pieces.size());
    auto nlist = profileNumber(ops[0].pieces[0], "segment_nlist");
    auto probed = profileNumber(ops[0].pieces[0], "lists_probed");
    ASSERT_TRUE(nlist); ASSERT_TRUE(probed);
    EXPECT_EQ(*nlist, *probed); // Full breadth, even though DEPTH rescans it.
    EXPECT_GT(stats.lists.load(), *probed);
    auto ids = resultIds(*req);
    req->done();
    KnnQuery::statsForTests = nullptr;
    ASSERT_GT(rounds.size(), 1u);
    EXPECT_EQ(VectorSearchRound::BREADTH, rounds[0].kind);
    std::set<int64_t> pooled;
    for (size_t i = 0; i < rounds.size(); i++) {
      const auto& round = rounds[i];
      EXPECT_EQ(200, round.result.work.physicalEntries);
      if (i > 0) {
        EXPECT_EQ(VectorSearchRound::DEPTH, round.kind);
        EXPECT_EQ(0, round.result.work.newListSelectorPasses);
        EXPECT_EQ(200, round.result.work.depthEntries);
      }
      for (const auto& hit : round.result.hits) pooled.insert(hit.valueRank);
    }
    EXPECT_EQ(198, stats.newListSelectorPasses.load());
    EXPECT_EQ((int64_t)rounds.size() * 200, stats.codesVisited.load());
    EXPECT_EQ((int64_t)(rounds.size() - 1) * 200, stats.depthEntries.load());
    EXPECT_EQ((int64_t)pooled.size(), stats.terminalReads.load());
    int64_t folds1 = KnnQuery::seenFoldsForTests.load(std::memory_order_relaxed);
    EXPECT_GT(folds1, folds0) << "query never deepened; fold path unexercised";
    // The eligible contract is binding: post-fold rounds must return only
    // fresh hits.  A stale hit means the selector wiring quietly disconnected
    // (deepen rounds would re-return the pool and the results would STILL
    // look right, because markSeen dedups - this counter is the tripwire).
    int64_t stale1 = KnnQuery::staleHitsForTests.load(std::memory_order_relaxed);
    EXPECT_EQ(stale1, stale0) << "an engine returned an already-pooled rank post-fold";

    auto* exact = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 4,
                             /*nprobe=*/0, /*refineCandidates=*/8, /*exact=*/true);
    exact->execute();
    auto exactIds = resultIds(*exact);
    exact->done();

    ASSERT_EQ(ids.size(), 4u);
    EXPECT_EQ(ids, exactIds);
    EXPECT_EQ(ids[0], "z");
    EXPECT_EQ(ids[1], "b");
    EXPECT_EQ(ids[2], "c");
    EXPECT_EQ(ids[3], "d");
    for (const auto& id : ids) EXPECT_NE(id, "del");
  }
}

TEST_F(KnnQueryTest, ivfPqCosineRawColumnRescoreNormalizes) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchemaCosineRaw(h.collection(), pqAnn(4, 2, 2), 4);

  h.index(flatdoc("id", std::string("east"), "embedding_v", std::vector<float>{5, 0, 0, 0}));
  h.index(flatdoc("id", std::string("b"), "embedding_v", std::vector<float>{3, 4, 0, 0}));
  h.index(flatdoc("id", std::string("c"), "embedding_v", std::vector<float>{4, 3, 0, 0}));
  for (int i = 0; i < 157; i++) {
    h.index(flatdoc("id", "f" + std::to_string(i), "embedding_v",
                    std::vector<float>{-1.0f - (float)i * 0.01f,
                                       10.0f + (float)(i % 11),
                                       (float)(i % 5) * 0.1f,
                                       0.25f}));
  }
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {7, 0, 0, 0}, 3,
                         /*nprobe=*/4, /*refineCandidates=*/192);
  req->execute();

  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "east");
  EXPECT_EQ(ids[1], "c");
  EXPECT_EQ(ids[2], "b");
  ASSERT_EQ(scores.size(), 3u);
  EXPECT_NEAR(scores[0], 1.0f, 1e-5);
  EXPECT_NEAR(scores[1], 0.8f, 1e-5);
  EXPECT_NEAR(scores[2], 0.6f, 1e-5);

  req->done();
}

TEST_F(KnnQueryTest, requestedNProbeCapsBreadthDeepening) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(2, 2, 2), 4);

  for (int i = 0; i < 160; i++) {
    float off = (float)i * 0.001f;
    h.index(flatdoc("id", "red" + std::to_string(i), "color_s", "red",
                    "embedding_v", std::vector<float>{off, off, 0.0f, 0.0f}));
  }
  for (int i = 0; i < 160; i++) {
    float off = (float)i * 0.001f;
    h.index(flatdoc("id", "blue" + std::to_string(i), "color_s", "blue",
                    "embedding_v", std::vector<float>{1000.0f + off, off, 0.0f, 0.0f}));
  }
  h.commit({"*"});

  auto buildBlue = [&](int32_t nprobe) {
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, "embedding_v", {0, 0, 0, 0}, 3, nprobe, /*refineCandidates=*/96);
    addMatchFilter(cur, "color_s", "blue");
    return req;
  };

  auto* capped = buildBlue(/*nprobe=*/1);
  capped->execute();
  EXPECT_EQ(capped->getMatchCount(), 0)
      << "request nprobe=1 should cap breadth and not broaden into the blue list";
  capped->done();

  auto* broaden = buildBlue(/*nprobe=*/0);
  broaden->execute();
  EXPECT_EQ(broaden->getMatchCount(), 3)
      << "without request nprobe, the host may broaden from the index default";
  auto ids = resultIds(*broaden);
  ASSERT_EQ(ids.size(), 3u);
  for (const auto& id : ids) {
    EXPECT_TRUE(id.starts_with("blue"));
  }
  broaden->done();
}

// Dimension mismatch: query vector has different dims than the index.
// Surfaces as an exception out of search execution.  SearchEngine currently
// logs+swallows the exception (so execute() returns), but we verify by
// checking that the response carries no docs and the engine logged the error.
//
// Note: this used to crash the arena.  TopDocsReq's ctor called createWeight,
// and protobuf's Arena::Create registered ~T() before the ctor body ran, so a
// throwing ctor left a half-constructed object scheduled for cleanup.  The fix
// moved createWeight to TopDocsReq::init() (runs after construction).  Luxir now
// also allocates ops via luxir::arenaCreate, which registers the destructor only
// after the ctor succeeds, so a throwing arena ctor is safe regardless.
TEST_F(KnnQueryTest, dimMismatchReturnsErrorResponse) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{1, 0, 0, 0}));
  h.commit({"*"});

  // Query is 3-d but index is 4-d.
  auto* req = makeKnnReq(*luxirNode, "embedding_v", {1, 0, 0}, 1);
  {
    ExpectLog quiet("Search request rejected");
    req->execute();
  }
  EXPECT_EQ(req->getMatchCount(), 0);
  EXPECT_EQ(resultIds(*req).size(), 0u);

  // A single response is returned with the error string populated.
  ASSERT_EQ(req->responses.size(), 1u);
  EXPECT_NE(req->errorMsg().find("dims 3 do not match segment dims 4"), std::string::npos);

  req->done();
}

TEST_F(KnnQueryTest, emptyQueryVectorReturnsErrorResponse) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{1, 0, 0}));
  h.commit();

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {}, 1);
  {
    ExpectLog quiet("Search request rejected");
    req->execute();
  }
  EXPECT_EQ(req->getMatchCount(), 0);
  EXPECT_TRUE(resultIds(*req).empty());
  ASSERT_EQ(req->responses.size(), 1u);
  EXPECT_NE(req->errorMsg().find("non-empty query vector"), std::string::npos);

  req->done();
}

// Cosine: stored vectors get unit-normalized at build; the query is also
// normalized before search, so direction-only matches score IP=1.  Verifies
// the actual numeric scores returned, not just doc order - catches
// regressions in either FAISS-side normalization (build-time renorm of
// stored vectors, query-side renorm in KnnQuery::Weight) or scoreFromDist
// for COSINE (which currently passes IP through unchanged).
TEST_F(KnnQueryTest, cosineMetric) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::COSINE);

  // Three vectors in distinct directions, all non-unit length so the
  // normalize paths actually do work:
  //   - "east" and "east_far" both point +x (parallel) -> cosine=1 vs query.
  //   - "north" points +y (orthogonal) -> cosine=0.
  //   - "back" points -x (antiparallel) -> cosine=-1.
  h.index(flatdoc("id", std::string("east"), "embedding_v", std::vector<float>{2, 0, 0}));
  h.index(flatdoc("id", std::string("east_far"), "embedding_v", std::vector<float>{5, 0, 0}));
  h.index(flatdoc("id", std::string("north"), "embedding_v", std::vector<float>{0, 3, 0}));
  h.index(flatdoc("id", std::string("back"), "embedding_v", std::vector<float>{-4, 0, 0}));
  h.commit({"*"});

  // Non-unit query in +x direction - gets normalized inside KnnQuery::Weight.
  auto* req = makeKnnReq(*luxirNode, "embedding_v", {7, 0, 0}, 4);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 4);
  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 4u);
  ASSERT_EQ(scores.size(), 4u);

  // The two east* docs share score=1; order between them is unspecified.
  std::set<std::string> top2(ids.begin(), ids.begin() + 2);
  EXPECT_TRUE(top2.count("east"));
  EXPECT_TRUE(top2.count("east_far"));
  EXPECT_NEAR(scores[0], 1.0f, 1e-5);
  EXPECT_NEAR(scores[1], 1.0f, 1e-5);

  // Third is "north" (orthogonal, score 0); fourth is "back" (anti-parallel,
  // score -1).  This catches accidental abs() / clamp() in score conversion.
  EXPECT_EQ(ids[2], "north");
  EXPECT_NEAR(scores[2], 0.0f, 1e-5);
  EXPECT_EQ(ids[3], "back");
  EXPECT_NEAR(scores[3], -1.0f, 1e-5);

  req->done();
}

TEST_F(KnnQueryTest, zeroOnlyCosineSegmentDoesNotPoisonColumnScan) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::COSINE);

  {
    ExpectLog quiet("skipping zero / near-zero vector");
    h.index(flatdoc("id", std::string("zero"), "embedding_v", std::vector<float>{0, 0, 0}));
    h.commit();
  }

  h.index(flatdoc("id", std::string("east"), "embedding_v", std::vector<float>{2, 0, 0}));
  h.index(flatdoc("id", std::string("north"), "embedding_v", std::vector<float>{0, 3, 0}));
  h.commit();

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {7, 0, 0}, 2);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 2);
  auto ids = resultIds(*req);
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_EQ(ids[0], "east");
  EXPECT_EQ(ids[1], "north");

  req->done();
}

// L2 score conversion: KnnQuery returns 1/(1+d^2), where d^2 is FAISS's
// squared L2.  Verify the formula end-to-end with concrete distances.
TEST_F(KnnQueryTest, l2Scores) {
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  // Squared distances from query [0,0]:
  //   "exact"  [0,0]    -> 0   -> score 1.0
  //   "one"    [1,0]    -> 1   -> score 0.5
  //   "two"    [2,0]    -> 4   -> score 0.2
  h.index(flatdoc("id", std::string("exact"), "embedding_v", std::vector<float>{0, 0}));
  h.index(flatdoc("id", std::string("one"), "embedding_v", std::vector<float>{1, 0}));
  h.index(flatdoc("id", std::string("two"), "embedding_v", std::vector<float>{2, 0}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {0, 0}, 3);
  req->execute();

  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 3u);
  ASSERT_EQ(scores.size(), 3u);

  EXPECT_EQ(ids[0], "exact");
  EXPECT_NEAR(scores[0], 1.0f, 1e-5);
  EXPECT_EQ(ids[1], "one");
  EXPECT_NEAR(scores[1], 0.5f, 1e-5);
  EXPECT_EQ(ids[2], "two");
  EXPECT_NEAR(scores[2], 0.2f, 1e-5);

  req->done();
}

TEST(KnnIntervalCollectorTest, finalFloorSupport) {
  auto check = []<bool Groups>() {
    RequestMemTracker tracker(0);
    KnnIntervalCollector<Groups> collector(2, tracker, "v");
    auto key = [](uint64_t value) {
      if constexpr (Groups) return CollapseKey{.singleton = std::nullopt, .components = {{true, (int64_t)value}}};
      else return value;
    };
    typename KnnIntervalCollector<Groups>::Batch batch(collector.memoryResource());
    // One unit with several values cannot establish a floor, even across
    // segments in Groups mode. BREADTH keeps these witnesses for the next round.
    batch.emplace_back(VectorEngineHit{12, 0, 0}, 10, 14, key(1), collector.memoryResource());
    batch.emplace_back(VectorEngineHit{13, Groups ? 1 : 0, 1}, 11, 15, key(1), collector.memoryResource());
    collector.offer(batch);
    std::vector<VectorEngineHit> exact;
    EXPECT_EQ(0, collector.unsupportedFloorShortfall(exact));
    batch.emplace_back(VectorEngineHit{14, 1, 2}, 12, 16, key(2), collector.memoryResource());
    collector.offer(batch);
    collector.compact();
    ASSERT_EQ(11, collector.floorScore());
    exact = {{12, 1, 2}, {10, 0, 0}};
    EXPECT_EQ(1, collector.unsupportedFloorShortfall(exact));
    exact[1].score = 11; // Equality supports the floor.
    EXPECT_EQ(0, collector.unsupportedFloorShortfall(exact));
    exact = {{9, 1, 2}, {8, 0, 0}};
    EXPECT_EQ(2, collector.unsupportedFloorShortfall(exact));
    // Exact witnesses and mandatory exact records can support T > the old
    // interval floor without rescoring the old witnesses below T.
    collector.offerExact({20, 1, 3}, key(3));
    collector.mandatory({21, 0, 4}, key(4), true);
    collector.compact();
    exact = {{21, 0, 4}, {20, 1, 3}};
    EXPECT_EQ(20, collector.floorScore());
    EXPECT_EQ(0, collector.unsupportedFloorShortfall(exact));
  };
  check.operator()<false>();
  check.operator()<true>();
}

// A similarity minimum drops records below it but never fills a witness slot.
TEST(KnnIntervalCollectorTest, minimumDropsRecordsNotWitnesses) {
  RequestMemTracker tracker(0);
  KnnIntervalCollector<false> collector(2, tracker, "v", 12.0f);
  auto* resource = collector.memoryResource();
  KnnIntervalCollector<false>::Batch batch(resource);
  batch.emplace_back(VectorEngineHit{10, 0, 0}, 9, 11, (uint64_t)1, resource);
  batch.emplace_back(VectorEngineHit{11, 0, 1}, 10, 11.5f, (uint64_t)2, resource);
  collector.offer(batch);
  EXPECT_EQ(9, collector.floorScore());
  EXPECT_EQ(12, collector.retentionFloor());
  EXPECT_TRUE(collector.retained().empty());
  EXPECT_EQ(2u, collector.unitCount());
  EXPECT_EQ(0, collector.takeAdmitted());
  batch.emplace_back(VectorEngineHit{13, 0, 2}, 12.5f, 14, (uint64_t)3, resource);
  collector.offer(batch);
  EXPECT_EQ(10, collector.floorScore());
  EXPECT_EQ(1u, collector.retained().size());
  EXPECT_EQ(1, collector.takeAdmitted());
  EXPECT_TRUE(collector.minimumDropped());
  // Only the witness at or above the minimum vouches for an exact unit.
  std::vector<VectorEngineHit> exact{{13, 0, 2}};
  EXPECT_EQ(0, collector.unsupportedFloorShortfall(exact));
  exact.clear();
  EXPECT_EQ(1, collector.unsupportedFloorShortfall(exact));
  collector.offerExact({12, 0, 4}, (uint64_t)4);
  EXPECT_EQ(1, collector.takeAdmitted());
  EXPECT_EQ(12, collector.floorScore());
}

TEST_F(KnnQueryTest, intervalWitnessesCountDocumentsNotValues) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  ScanGrainGuard grains(1, 1);
  CollectionHelper h("main");
  for (int bits : {1, 4, 8}) {
    SCOPED_TRACE(bits);
    h.clear();
    installMultiVecSchema(h.collection(), api::VectorMetric::IP, rabitqAnn(4, bits), 4);
    for (int doc = 0; doc < 32; doc++) {
      std::vector<std::vector<float>> values;
      for (int value = 0; value < (doc < 3 ? 50 : 1); value++) {
        values.push_back({100.0f - doc - value * 0.001f, 0, 0, 0});
      }
      h.index(flatdoc("id", std::to_string(doc), "emb_vs", values));
    }
    h.commit({"*"});
    auto exact = localReq(h.getSearchEngine());
    configKnn(exact->collection("main").topDocs("q"), "emb_vs", {1, 0, 0, 0}, 10, 0, 0, true);
    exact->execute();
    EXPECT_OK(exact);
    ASSERT_EQ(resultIds(*exact).size(), 10u);
    for (int parallel : {1, -1}) {
      KnnQuery::Stats stats;
      SearchOverridesGuard counters(KnnQuery::statsForTests);
      KnnQuery::statsForTests = &stats;
      auto req = localReq(h.getSearchEngine());
      configKnn(req->collection("main").topDocs("q"), "emb_vs", {1, 0, 0, 0}, 10, 0, 0, false, 1.0f);
      req->execute(parallel);
      EXPECT_OK(req);
      EXPECT_EQ(resultIds(*req), resultIds(*exact));
      EXPECT_EQ(stats.scanned.load(), 179);
      EXPECT_EQ(0, stats.unsupportedFloors.load());
      EXPECT_EQ(0, stats.unsupportedFloorShortfall.load());
    }
  }
}

TEST_F(KnnQueryTest, intervalBreadthCarriesWitnessesWithoutRescanningLists) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(16, 8), 4);
  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", std::to_string(i), "eligible_s", i == 0 || i >= 145 ? "yes" : "no",
        "emb_vs", std::vector<std::vector<float>>{{(float)i + 1, 0, 0, 0}, {(float)i + 1.25f, 0, 0, 0}}));
  }
  h.commit({"*"});
  h.deleteByIds(std::vector<std::string>{"149"}, UpdateMessage::COMMIT);
  for (int parallel : {1, -1}) {
    KnnQuery::Stats stats;
    SearchOverridesGuard counters(KnnQuery::statsForTests, KnnQuery::tuning.selector);
    KnnQuery::tuning.selector = KnnPlanner::Selector::RESOLVE;
    std::vector<RecordedVectorRound> rounds;
    EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
    KnnQuery::statsForTests = &stats;
    auto req = localReq(h.getSearchEngine());
    req->collection("main").profile();
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, "emb_vs", {0, 0, 0, 0}, 3);
    addMatchFilter(cur, "eligible_s", "yes");
    req->execute(parallel);
    EXPECT_OK(req);
    EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"0", "145", "146"}));
    EXPECT_GT(stats.rounds.load(), 1);
    ASSERT_GT(rounds.size(), 1u);
    EXPECT_GT(rounds[0].result.work.resolveMono, 0);
    EXPECT_EQ(nullptr, rounds[0].eligibleData);
    for (size_t r = 1; r < rounds.size(); r++) {
      EXPECT_EQ(VectorSearchRound::BREADTH, rounds[r].kind);
      EXPECT_NE(nullptr, rounds[r].eligibleData);
      EXPECT_EQ(0, rounds[r].result.work.resolveMono);
      EXPECT_EQ(rounds[r].result.work.physicalEntries, rounds[r].result.work.selectorBitmap);
    }
    EXPECT_EQ(30, stats.foldedEligible.load());
    EXPECT_EQ(30, stats.foldedRemaining.load());
    EXPECT_LE(stats.scanned.load(), 32);
    EXPECT_EQ(stats.seedReads.load(), 3);
    EXPECT_LE(stats.seedReads.load() + stats.remainingReads.load(), stats.retainedTerminal.load());
    EXPECT_EQ(0, stats.unsupportedFloors.load());
    EXPECT_EQ(0, stats.unsupportedFloorShortfall.load());
    ASSERT_TRUE(req->responses.back()->proto.profile.has_value());
    int diagnostics = 0;
    for (const auto& op : req->responses.back()->proto.profile->ops) for (const auto& piece : op.pieces)
      for (auto note : piece.details)
        diagnostics += note == "query_unsupported_floors=0; query_unsupported_floor_shortfall=0";
    EXPECT_EQ(1, diagnostics);
  }
}

// A similarity threshold seeds interval retention: the result is the
// unthresholded top k cut at the threshold, with fewer retained records and
// terminal reads, and no more rounds. An unreachable IP or cosine threshold
// retains and reads nothing.
TEST_F(KnnQueryTest, similarityThresholdPrunesIntervalRecords) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  CollectionHelper h("main");
  int64_t baseRetained = 0, cutRetained = 0, baseReads = 0, cutReads = 0;
  for (auto metric : {api::VectorMetric::L2, api::VectorMetric::IP, api::VectorMetric::COSINE}) {
    for (bool multi : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "metric=" << (int)metric << " multi=" << multi);
      h.clear();
      const char* field = multi ? "emb_vs" : "embedding_v";
      if (multi) installMultiVecSchema(h.collection(), metric, rabitqAnn(16, 4), 8);
      else installVecSchema(h.collection(), metric, rabitqAnn(16, 4), 8);
      std::mt19937 rng(11);
      std::normal_distribution<float> gauss;
      auto gaussVec = [&]() {
        std::vector<float> v(8);
        for (auto& x : v) x = gauss(rng);
        return v;
      };
      std::vector<Doc> docs;
      for (int i = 0; i < 1024; i++) {
        if (multi) docs.push_back(flatdoc("id", std::to_string(i), field,
            std::vector<std::vector<float>>{gaussVec(), gaussVec()}));
        else docs.push_back(flatdoc("id", std::to_string(i), field, gaussVec()));
      }
      h.indexAll(docs);
      h.commit({"*"});
      std::vector<float> query = gaussVec();
      struct Run { std::vector<std::string> ids; std::vector<float> scores; int64_t retained, reads, rounds; };
      auto run = [&](std::optional<float> similarity) {
        KnnQuery::Stats stats;
        SearchOverridesGuard counters(KnnQuery::statsForTests);
        KnnQuery::statsForTests = &stats;
        auto req = localReq(h.getSearchEngine());
        auto& cur = req->collection("main").topDocs("q");
        cur.getScores().countLimit().fields({"id"});
        cur.rawQuery() = qb::knn(cur.mr(), field, std::span<const float>(query), 10, 0, false, 0, 0, similarity);
        // Serial: parallel scan tasks share the pruning floor, so two runs can
        // differ in the work they do.
        req->execute(1);
        EXPECT_OK(req);
        return Run{resultIds(*req), resultScores(*req), stats.retainedTerminal.load(),
                   stats.terminalReads.load(), stats.rounds.load()};
      };
      auto base = run(std::nullopt);
      ASSERT_EQ(10u, base.ids.size());
      ASSERT_EQ(10u, base.scores.size());
      ASSERT_GT(base.scores[4], base.scores[5]);
      // A threshold between the 5th and 6th scores, in the metric's space.
      float score = (base.scores[4] + base.scores[5]) / 2;
      float similarity = metric == api::VectorMetric::L2 ? std::sqrt(1.0f / score - 1.0f) : score;
      auto cut = run(similarity);
      EXPECT_EQ(std::vector<std::string>(base.ids.begin(), base.ids.begin() + 5), cut.ids);
      EXPECT_EQ(std::vector<float>(base.scores.begin(), base.scores.begin() + 5), cut.scores);
      EXPECT_LE(cut.retained, base.retained);
      EXPECT_LE(cut.rounds, base.rounds);
      baseRetained += base.retained; cutRetained += cut.retained;
      baseReads += base.reads; cutReads += cut.reads;

      auto none = run(metric == api::VectorMetric::L2 ? 0.0f : 1.0e6f);
      EXPECT_TRUE(none.ids.empty());
      EXPECT_LE(none.rounds, base.rounds);
      if (metric != api::VectorMetric::L2) {
        // L2 upper scores clamp to 1, which a zero distance threshold reaches.
        EXPECT_EQ(0, none.retained);
        EXPECT_EQ(0, none.reads);
      }
    }
  }
  EXPECT_LT(cutRetained, baseRetained);
  EXPECT_LT(cutReads, baseReads);
}

// An approximate engine (the PQ shape: scores bucketed, order inverted within
// each bucket) must be corrected by the host: rescore appended candidates
// from the full-precision column, sort, then collapse.  Without the rescore
// the inverted order collapses to the wrong docs (a, d, c) at bucket scores.
TEST_F(KnnQueryTest, approximateScoresRescoredFromColumn) {
  EngineWrapperGuard guard([](VectorEngine& flat) {
    return std::make_unique<QuantizingEngine>(flat);
  });
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);

  h.index(flatdoc("id", std::string("a"), "emb_vs",
                  std::vector<std::vector<float>>{{1, 0, 0}, {0.99f, 0, 0}, {0.98f, 0, 0}}));
  h.index(flatdoc("id", std::string("b"), "emb_vs",
                  std::vector<std::vector<float>>{{0.5f, 0, 0}}));
  h.index(flatdoc("id", std::string("c"), "emb_vs",
                  std::vector<std::vector<float>>{{0.4f, 0, 0}}));
  h.index(flatdoc("id", std::string("d"), "emb_vs",
                  std::vector<std::vector<float>>{{0.3f, 0, 0}}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "emb_vs", {1, 0, 0}, 3);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 3);
  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "a");
  EXPECT_EQ(ids[1], "b");
  EXPECT_EQ(ids[2], "c");
  ASSERT_EQ(scores.size(), 3u);
  EXPECT_NEAR(scores[0], 1.0f, 1e-5);          // d^2 = 0
  EXPECT_NEAR(scores[1], 1.0f / 1.25f, 1e-5);  // d^2 = 0.25
  EXPECT_NEAR(scores[2], 1.0f / 1.36f, 1e-5);  // d^2 = 0.36

  req->done();
}

// A mixed merge (some segments exact, some approximate - the flat+IVF
// composition shape) must rescore ONLY the approximate segments' hits.  The
// wrapper shifts the exact-claimed segment's scores by +0.25: those scores
// surviving to the response proves their column re-read was skipped, while
// the quantized segment's hits coming back at full precision proves the
// rescore still ran where needed.
TEST_F(KnnQueryTest, mixedExactSegmentsSkipColumnRescore) {
  EngineWrapperGuard guard([](VectorEngine& flat) {
    return std::make_unique<PartiallyExactEngine>(flat, 0, 0.25f);
  });
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2);

  // Segment 0: the exact-claimed segment.
  h.index(flatdoc("id", std::string("a1"), "embedding_v", std::vector<float>{1.0f, 0, 0}));
  h.index(flatdoc("id", std::string("a2"), "embedding_v", std::vector<float>{0.9f, 0, 0}));
  h.commit();
  // Segment 1: the approximate segment.  Both scores quantize into the same
  // 0.5 bucket, so only a column rescore restores their order and values.
  h.index(flatdoc("id", std::string("b1"), "embedding_v", std::vector<float>{0.95f, 0, 0}));
  h.index(flatdoc("id", std::string("b2"), "embedding_v", std::vector<float>{0.5f, 0, 0}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {1, 0, 0}, 4);
  req->execute();

  EXPECT_EQ(req->getMatchCount(), 4);
  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 4u);
  EXPECT_EQ(ids[0], "a1");
  EXPECT_EQ(ids[1], "a2");
  EXPECT_EQ(ids[2], "b1");
  EXPECT_EQ(ids[3], "b2");
  ASSERT_EQ(scores.size(), 4u);
  EXPECT_NEAR(scores[0], 1.25f, 1e-5);                 // 1.0 + shift: not re-read
  EXPECT_NEAR(scores[1], 1.0f / 1.01f + 0.25f, 1e-5);  // shifted: not re-read
  EXPECT_NEAR(scores[2], 1.0f / 1.0025f, 1e-5);        // rescored from column
  EXPECT_NEAR(scores[3], 1.0f / 1.25f, 1e-5);          // rescored from column

  req->done();
}

// COSINE with normalize_on_write=false stores RAW vectors in the column, so
// the rescore path must renormalize each candidate on the fly (the segment's
// column is not recorded as unit vectors).  The quantizing wrapper forces a
// rescore; correct cosine order AND scores prove the raw-column normalization
// ran (without it, rescore would return raw dot products like 5.0).
TEST_F(KnnQueryTest, cosineRawColumnRescoreNormalizes) {
  EngineWrapperGuard guard([](VectorEngine& flat) {
    return std::make_unique<QuantizingEngine>(flat);
  });
  CollectionHelper h("main");
  installVecSchemaCosineRaw(h.collection());

  // Raw (non-unit) vectors with distinct cosines vs the +x query direction:
  //   east (5,0,0) -> 1.0,  c (4,3,0) -> 0.8,  b (3,4,0) -> 0.6
  // 0.8 and 0.6 land in the same quantization bucket (0.5) and arrive
  // inverted; only a normalize-on-rescore from the raw column restores c
  // ahead of b.
  h.index(flatdoc("id", std::string("east"), "embedding_v", std::vector<float>{5, 0, 0}));
  h.index(flatdoc("id", std::string("b"), "embedding_v", std::vector<float>{3, 4, 0}));
  h.index(flatdoc("id", std::string("c"), "embedding_v", std::vector<float>{4, 3, 0}));
  h.commit({"*"});

  auto* req = makeKnnReq(*luxirNode, "embedding_v", {7, 0, 0}, 3);
  req->execute();

  auto ids = resultIds(*req);
  auto scores = resultScores(*req);
  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], "east");
  EXPECT_EQ(ids[1], "c");
  EXPECT_EQ(ids[2], "b");
  ASSERT_EQ(scores.size(), 3u);
  EXPECT_NEAR(scores[0], 1.0f, 1e-5);
  EXPECT_NEAR(scores[1], 0.8f, 1e-5);
  EXPECT_NEAR(scores[2], 0.6f, 1e-5);

  req->done();
}

TEST_F(KnnQueryTest, filteredFlatWalkMatchesCosineOracle) {
  for (int shape : {0, 1, 2, 3}) {
    CollectionHelper h("main");
    h.clear();
    bool multi = shape >= 2, sparse = shape % 2 != 0;
    std::string field = multi ? "emb_vs" : "emb_v";
    SchemaBuilder b;
    auto& f = b.field(field);
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.dims = 3;
    f.metric = api::VectorMetric::COSINE;
    f.normalize_on_write = false;
    if (multi) f.multi = api::FieldDef::MultiMode::DEFAULT;
    b.set(h.collection());
    std::vector<std::vector<std::vector<float>>> vectors(1600);
    std::vector<Doc> docs;
    for (int i = 0; i < 1600; i++) {
      auto doc = flatdoc("id", std::to_string(i));
      if (!sparse || i % 4 != 0) {
        for (int v = 0; v < (multi ? 1 + i % 4 : 1); v++)
          vectors[i].push_back({(float)(i + 1 + v * 7), (float)(1601 - i), 3.0f});
        if (multi) doc.emplace_back(field, vectors[i]);
        else doc.emplace_back(field, vectors[i][0]);
      }
      docs.push_back(std::move(doc));
    }
    h.indexAll(docs, UpdateMessage::COMMIT);
    for (bool deletes : {false, true}) {
      if (deletes) h.deleteByIds({"13", "100"}, UpdateMessage::COMMIT);
      auto reader = h.getIndexWriter()->snapshots.readers.getReader();
      ASSERT_EQ(1u, reader->segments().size());
      auto& seg = reader->segments()[0];
      ASSERT_EQ(nullptr, seg.getAuxReader("vec." + field));
      const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr(field);
      for (bool bits : {false, true}) {
        std::vector<int32_t> members;
        for (int i = 0; i < 1600; i++) {
          if (deletes && (i == 13 || i == 100)) continue;
          if (bits ? i % 3 != 0 : (i == 1 || i == 13 || i == 100 || i == 503 || i == 1599)) members.push_back(i);
        }
        ArrDocSet array(std::vector<int32_t>(members.begin(), members.end()));
        RAMBitDocSet bitmap(1600);
        for (int doc : members) bitmap.mutableBits().set(doc);
        DocSet* domain = bits ? (DocSet*)&bitmap : &array;
        std::vector<std::pair<float, int32_t>> expected;
        int64_t vectorCount = 0;
        for (int doc : members) {
          if (vectors[doc].empty()) continue;
          float best = -1;
          for (const auto& v : vectors[doc]) {
            best = std::max(best, v[0] / std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]));
            vectorCount++;
          }
          expected.emplace_back(best, doc);
        }
        const auto& info = *reader->field(field).at(0);
        VectorReader vr(seg.postingsReader(), info);
        auto unfiltered = KnnQuery::countEligible(vr, seg.liveDocSet(), seg.liveDocs(), seg.maxDoc());
        EXPECT_TRUE(unfiltered.unfiltered);
        int64_t liveDocs = 0, liveVectors = 0;
        for (int doc = 0; doc < 1600; doc++) {
          if (deletes && (doc == 13 || doc == 100)) continue;
          liveDocs += !vectors[doc].empty(); liveVectors += (int64_t)vectors[doc].size();
        }
        EXPECT_EQ(liveDocs, unfiltered.eligibleDocs);
        EXPECT_EQ(multi && deletes ? vr.numVectors() : liveVectors, unfiltered.eligibleVectors);
        auto counts = KnnQuery::countEligible(vr, domain, seg.liveDocs(), seg.maxDoc());
        EXPECT_EQ((int64_t)expected.size(), counts.eligibleDocs);
        EXPECT_FALSE(counts.unfiltered);
        EXPECT_EQ(vectorCount, counts.eligibleVectors);
        std::sort(expected.begin(), expected.end(), std::greater<>());
        if (expected.size() > 7) expected.resize(7);
        for (bool exact : {false, true}) for (double threshold : {-1.0, 0.6, std::numeric_limits<double>::infinity()}) {
          SCOPED_TRACE(::testing::Message() << shape << deletes << bits << exact << threshold);
          SearchOverridesGuard saved(KnnQuery::tuning.flatDomainDensityThreshold, KnnQuery::statsForTests);
          KnnQuery::tuning.flatDomainDensityThreshold = threshold;
          KnnQuery::Stats stats;
          KnnQuery::statsForTests = &stats;
          MemPool pool;
          Query::Context context(pool, *reader);
          std::vector<float> q{1, 0, 0};
          KnnQuery query(field, type, q, 7, 0, 0, 0, exact);
          auto* weight = query.createWeight(context, Query::NEED_SCORES);
          std::array<DocSet*, 1> domains{domain};
          Query::Weight::PrepareContext prepare(*reader, domains, nullptr, nullptr);
          auto prepared = weight->prepare(prepare);
          auto* scorer = prepared->createScorer(pool, seg);
          std::map<int32_t, float> actual;
          if (scorer) for (int doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next())
            actual[doc] = scorer->score();
          ASSERT_EQ(expected.size(), actual.size());
          for (auto [score, doc] : expected) {
            ASSERT_TRUE(actual.contains(doc));
            EXPECT_NEAR(score, actual[doc], 1e-6);
          }
          EXPECT_EQ(vectorCount, stats.vectorsScored.load());
          bool walks = threshold >= 0 && (shape != 0 || (double)domain->card() / vr.docsWithField() <= threshold);
          if (walks) {
            EXPECT_EQ(domain->card(), stats.domainDocsVisited.load());
            EXPECT_EQ(0, stats.domainProbes.load());
          } else { EXPECT_EQ(0, stats.domainDocsVisited.load()); }
        }
      }
    }
  }
}

TEST_F(KnnQueryTest, filteredFlatWorkIgnoresSurroundingColumn) {
  SearchOverridesGuard saved(KnnQuery::tuning.flatDomainDensityThreshold, KnnQuery::statsForTests);
  KnnQuery::tuning.flatDomainDensityThreshold = INFINITY;
  for (int shape : {0, 1, 2}) for (int count : {100, 2000}) {
    CollectionHelper h("main");
    h.clear();
    if (shape == 2) installMultiVecSchema(h.collection(), api::VectorMetric::L2);
    else installVecSchema(h.collection(), api::VectorMetric::L2);
    std::string field = shape == 2 ? "emb_vs" : "emb_v";
    std::vector<Doc> docs;
    for (int i = 0; i < count; i++) {
      bool match = i >= count / 2 && i < count / 2 + 3;
      auto doc = flatdoc("id", std::to_string(i), "keep_s", match ? "yes" : "no");
      if (shape == 2) doc.emplace_back(field, std::vector<std::vector<float>>{{(float)i, 0}, {0, (float)i}});
      else if (shape == 0 || match || i % 2) doc.emplace_back(field, std::vector<float>{(float)i, 0});
      docs.push_back(std::move(doc));
    }
    h.indexAll(docs, UpdateMessage::COMMIT);
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto* req = LocalReq::create(luxirNode->getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, field, {0, 0}, 3);
    addMatchFilter(cur, "keep_s", "yes");
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(3, req->getMatchCount());
    EXPECT_EQ(3, stats.domainDocsVisited.load());
    EXPECT_EQ(0, stats.domainProbes.load());
    EXPECT_EQ(shape == 2 ? 6 : 3, stats.vectorsScored.load());
    req->done();
    KnnQuery::statsForTests = nullptr;
  }
}

TEST_F(KnnQueryTest, filterMatchingEveryLiveDocRunsUnfiltered) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::statsForTests);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(8, 2, 2), 4);
  for (int i = 0; i < 512; i++)
    h.index(flatdoc("id", std::to_string(i), "all_s", "yes", "keep_s", i == 7 ? "no" : "yes",
        "emb_v", std::vector<float>{(float)i + 1, 0, 0, 0}));
  h.commit({"*"});
  auto run = [&](std::string_view filter) {
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->topDocs("q");
    configKnn(cur, "emb_v", {0, 0, 0, 0}, 5);
    if (!filter.empty()) addMatchFilter(cur, filter, "yes");
    req->execute(false);
    EXPECT_OK(req);
    KnnQuery::statsForTests = nullptr;
    return std::tuple{resultIds(*req), stats.work.selectorNone, stats.work.selectorBitmap, stats.targetExamined.load()};
  };
  // Without deletes the full filter scans with no selector, like no filter.
  auto unfiltered = run("");
  EXPECT_GT(std::get<1>(unfiltered), 0);
  EXPECT_EQ(unfiltered, run("all_s"));
  // With deletes, a filter whose only misses are deleted is the live set.
  h.deleteByIds({"7"}, UpdateMessage::COMMIT);
  unfiltered = run("");
  EXPECT_GT(std::get<2>(unfiltered), 0);
  EXPECT_EQ(unfiltered, run("keep_s"));
}

TEST_F(KnnQueryTest, filteredFlatExcludesPooledDocumentRun) {
  class ExcludingEngine final : public VectorEngine {
    VectorEngine& inner;
  public:
    explicit ExcludingEngine(VectorEngine& inner) : inner(inner) {}
    VectorSearchResult search(const VectorSearchRequest& request) override {
      // The middle vector is doc a's prior max-sim emission. Clearing it
      // must exclude the whole run, including both still-set neighbours.
      std::array<uint8_t, 1> bits{0xfd};
      std::array<std::span<const uint8_t>, 1> eligible{bits};
      auto next = request;
      next.eligible = eligible;
      return inner.search(next);
    }
  };
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);
  h.indexAll({flatdoc("id", "a", "keep_s", "yes", "emb_vs",
                     std::vector<std::vector<float>>{{1, 0}, {0, 0}, {2, 0}}),
              flatdoc("id", "b", "keep_s", "yes", "emb_vs",
                     std::vector<std::vector<float>>{{3, 0}}),
              // Excluded, so the filter is not the whole live set.
              flatdoc("id", "c", "keep_s", "no", "emb_vs",
                     std::vector<std::vector<float>>{{9, 0}})}, UpdateMessage::COMMIT);
  SearchOverridesGuard saved(KnnQuery::tuning.flatDomainDensityThreshold, KnnQuery::statsForTests);
  KnnQuery::tuning.flatDomainDensityThreshold = INFINITY;
  EngineWrapperGuard wrapper([](VectorEngine& engine) { return std::make_unique<ExcludingEngine>(engine); });
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  auto* req = LocalReq::create(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  configKnn(cur, "emb_vs", {0, 0}, 2);
  addMatchFilter(cur, "keep_s", "yes");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(std::vector<std::string>{"b"}, resultIds(*req));
  EXPECT_EQ(1, stats.vectorsScored.load());
  EXPECT_EQ(2, stats.domainDocsVisited.load());
  req->done();
}

TEST_F(KnnQueryTest, emptyVectorDomainSkipsOverlayLoad) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 1), 4);
  for (int i = 0; i < 160; i++) {
    auto doc = flatdoc("id", std::to_string(i));
    if (i % 2) doc.emplace_back("emb_v", std::vector<float>{(float)i, 0, 0, 0});
    h.index(doc);
  }
  h.commit({"*"});
  h.deleteByIds({"159"}, UpdateMessage::COMMIT);
  for (bool otherSegment : {false, true}) {
    if (otherSegment) {
      h.index(flatdoc("id", "other", "emb_v", std::vector<float>{0, 0, 0, 0}), UpdateMessage::COMMIT);
    }
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(otherSegment ? 2u : 1u, reader->segments().size());
    ASSERT_NE(nullptr, reader->segments()[0].getAuxReader("vec.emb_v"));
    const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr("emb_v");
    for (bool bits : {false, true}) for (bool empty : {false, true}) {
      ArrDocSet array(empty ? std::vector<int32_t>{} : std::vector<int32_t>{0, 2, 100, 158});
      RAMBitDocSet bitmap(160);
      array.forEach([&](int doc) { bitmap.mutableBits().set(doc); });
      KnnQuery::Stats stats;
      SearchOverridesGuard saved(KnnQuery::statsForTests);
      KnnQuery::statsForTests = &stats;
      MemPool pool;
      Query::Context context(pool, *reader);
      std::vector<float> q{0, 0, 0, 0};
      KnnQuery query("emb_v", type, q, 10);
      auto* weight = query.createWeight(context, Query::NEED_SCORES);
      std::vector<DocSet*> domains(reader->segments().size(), nullptr);
      domains[0] = bits ? (DocSet*)&bitmap : &array;
      Query::Weight::PrepareContext prepare(*reader, domains, nullptr, nullptr);
      int64_t builds = KnnQuery::rankLiveBitmapBuildsForTests.load();
      auto prepared = weight->prepare(prepare);
      EXPECT_EQ(builds, KnnQuery::rankLiveBitmapBuildsForTests.load());
      auto* scorer = prepared->createScorer(pool, reader->segments()[0]);
      EXPECT_TRUE(scorer == nullptr || scorer->next() == PostingsReader::END);
      EXPECT_EQ(otherSegment ? 1 : 0, stats.slotsBuilt.load());
      EXPECT_EQ(0, stats.faissIndexCalls.load());
      EXPECT_EQ(otherSegment ? 1 : 0, stats.vectorsScored.load());
      if (otherSegment) {
        auto* other = prepared->createScorer(pool, reader->segments()[1]);
        ASSERT_NE(nullptr, other);
        EXPECT_EQ(0, other->next());
      }
    }
  }
}

TEST_F(KnnQueryTest, scanAndRescoreFanoutSpawnCounts) {
  for (int segments : {1, 4}) {
    CollectionHelper h("knn_spawn" + std::to_string(segments));
    installVecSchema(h.collection(), api::VectorMetric::L2);
    for (int seg = 0; seg < segments; seg++) {
      std::vector<Doc> docs;
      for (int i = 0; i < 16; i++) {
        docs.push_back(flatdoc("id", std::to_string(seg * 16 + i), "embedding_v",
                              std::vector<float>{(float)(seg * 16 + i), 0, 0, 0}));
      }
      h.indexAll(docs, UpdateMessage::COMMIT);
    }
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ((size_t)segments, reader->segments().size());
    auto schema = h.collection().getSchema();
    auto& fieldType = *(VectorFieldType*)schema->getFieldTypePtr("embedding_v");
    std::vector<float> queryVec{0, 0, 0, 0};
    for (bool parallel : {false, true}) {
      for (bool approximate : {false, true}) {
        for (int64_t grain : {1, 1000}) {
          SCOPED_TRACE(::testing::Message() << segments << " units, parallel=" << parallel
                       << ", approximate=" << approximate << ", grain=" << grain);
          ScanGrainGuard grains(1, grain);
          EngineWrapperGuard wrapper([](VectorEngine& engine) {
            return std::make_unique<QuantizingEngine>(engine);
          });
          if (!approximate) KnnQuery::engineWrapperForTests = nullptr;
          MemPool pool;
          Query::Context context(pool, *reader);
          KnnQuery query("embedding_v", fieldType, queryVec, segments * 16,
                         0, segments * 16, 0, !approximate);
          auto* weight = query.createWeight(context, Query::NEED_SCORES);
          std::vector<DocSet*> domains(segments, nullptr);
          FanoutScope fanout(nullptr, FanoutPolicy::EVERY);
          Query::Weight::PrepareContext prepare(*reader, domains, parallel ? &fanout : nullptr, nullptr);
          std::unique_ptr<Query::Weight::PreparedWeight> prepared;
          int64_t spawns;
          {
            TaskSpawnCounter counter;
            prepared = weight->prepare(prepare);
            spawns = counter.count();
          }
          int64_t expected = parallel ? segments - 1 : 0;
          // Grain 1 splits every rescore bucket, so count at least one task each.
          if (parallel && approximate && grain == 1) EXPECT_GE(spawns, expected + segments - 1);
          else EXPECT_EQ(expected, spawns);
          int hits = 0;
          for (auto& segment : reader->segments()) {
            auto* scorer = prepared->createScorer(pool, segment);
            ASSERT_NE(nullptr, scorer);
            while (scorer->next() != PostingsReader::END) hits++;
          }
          EXPECT_EQ(segments * 16, hits);
        }
      }
    }
  }
}

TEST_F(KnnQueryTest, ivfScanGrainSpawnCounts) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 160; i++) {
    h.index(flatdoc("id", std::to_string(i), "embedding_v",
                    std::vector<float>{(float)i, 0, 0, 0}));
  }
  h.commit({"*"});
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  ASSERT_NE(nullptr, reader->segments()[0].getAuxReader("vec.embedding_v"));
  auto schema = h.collection().getSchema();
  auto& fieldType = *(VectorFieldType*)schema->getFieldTypePtr("embedding_v");
  std::vector<float> queryVec{0, 0, 0, 0};
  for (bool parallel : {false, true}) {
    for (int64_t grain : {1, 1000}) {
      SCOPED_TRACE(::testing::Message() << "parallel=" << parallel << ", grain=" << grain);
      ScanGrainGuard grains(grain, 1 << 20);
      MemPool pool;
      Query::Context context(pool, *reader);
      KnnQuery query("embedding_v", fieldType, queryVec, 10, 4, 160, 1, false);
      auto* weight = query.createWeight(context, Query::NEED_SCORES);
      std::array<DocSet*, 1> domains{nullptr};
      FanoutScope fanout(nullptr, FanoutPolicy::EVERY);
      Query::Weight::PrepareContext prepare(*reader, domains, parallel ? &fanout : nullptr, nullptr);
      std::unique_ptr<Query::Weight::PreparedWeight> prepared;
      int64_t spawns;
      {
        TaskSpawnCounter counter;
        prepared = weight->prepare(prepare);
        spawns = counter.count();
      }
      EXPECT_EQ(parallel && grain == 1 ? 3 : 0, spawns);
      auto* scorer = prepared->createScorer(pool, reader->segments()[0]);
      ASSERT_NE(nullptr, scorer);
      int hits = 0;
      while (scorer->next() != PostingsReader::END) hits++;
      EXPECT_EQ(10, hits);
    }
  }
}

TEST_F(KnnQueryTest, identityIncludesQueryBitsButNotBuildSettings) {
  std::array<float, 4> vector{0.3f, -0.7f, 0.2f, 1.1f};
  for (auto codec : {VectorAnnConfig::PQ, VectorAnnConfig::RABITQ}) {
    VectorAnnConfig ann;
    ann.codec = codec;
    VectorFieldType first("v", 4, FieldType::COLUMN_STORED, VectorFieldType::METRIC_IP, false, false,
                          VectorEncoding::F32, ann);
    ann.rabitqQueryBits = 0;
    VectorFieldType bits("v", 4, FieldType::COLUMN_STORED, VectorFieldType::METRIC_IP, false, false,
                          VectorEncoding::F32, ann);
    ann = first.ann();
    ann.nlist = 100;
    ann.pqM = 2;
    ann.rabitqBits = 4;
    VectorFieldType build("v", 4, FieldType::COLUMN_STORED, VectorFieldType::METRIC_IP, false, false,
                          VectorEncoding::F32, ann);
    KnnQuery a("v", first, vector, 3), b("v", bits, vector, 3), c("v", build, vector, 3);
    EXPECT_FALSE(a.equals(b));
    EXPECT_NE(a.hash(), b.hash());
    EXPECT_TRUE(a.equals(c));
    EXPECT_EQ(a.hash(), c.hash());
  }
}

TEST_F(KnnQueryTest, plannerUsesHasVectorIntersectionWithoutLoadingAnn) {
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.routing, KnnQuery::statsForTests);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 1), 4);
  for (int i = 0; i < 1000; i++) {
    auto doc = flatdoc("id", std::to_string(i), "keep_s", i % 10 == 0 ? "yes" : "no");
    if (i % 10 == 0) doc.emplace_back("embedding_v", std::vector<float>{(float)i, 0, 0, 0});
    h.index(doc);
  }
  h.commit({"*"});
  ASSERT_NE(h.getIndexWriter()->snapshots.readers.getReader()->segments()[0].getAuxReader("vec.embedding_v"), nullptr);
  h.deleteByIds(std::vector<std::string>{"0"}, UpdateMessage::COMMIT);
  for (auto mode : {KnnQuery::Routing::AUTO, KnnQuery::Routing::FORCE_EXACT, KnnQuery::Routing::FORCE_IVF}) {
    KnnQuery::tuning.routing = mode;
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(h.getSearchEngine());
    req->collection("main").profile();
    auto& cur = req->topDocs("q");
    configKnn(cur, "embedding_v", {0, 0, 0, 0}, 3, 0, 0, false, 1);
    addMatchFilter(cur, "keep_s", "yes");
    req->execute();
    ASSERT_OK(req);
    EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"10", "20", "30"}));
    bool exact = mode != KnnQuery::Routing::FORCE_IVF;
    EXPECT_EQ(stats.faissIndexCalls.load(), exact ? 0 : 1);
    EXPECT_EQ(stats.plannedExact.load(), exact ? 1 : 0);
    EXPECT_EQ(stats.plannedIvf.load(), exact ? 0 : 1);
    ASSERT_TRUE(req->responses.back()->proto.profile.has_value());
    bool found = false;
    for (const auto& op : req->responses.back()->proto.profile->ops) for (const auto& piece : op.pieces) {
      if (piece.kind != "knn") continue;
      found = true;
      EXPECT_EQ(piece.cardinality, 99);
      EXPECT_EQ(piece.domain_size, 99);
      EXPECT_EQ(piece.strategy, exact ? "exact" : "ivf");
      bool eligible = false;
      for (auto note : piece.details) eligible |= note.find("eligible_vectors=99;") != std::string_view::npos;
      EXPECT_TRUE(eligible);
    }
    EXPECT_TRUE(found);
    if (!exact) {
      EXPECT_EQ(0, stats.work.resolveSelect);
      EXPECT_GT(stats.work.foldDocs, 0);
      EXPECT_GT(stats.work.selectorBitmap, 0);
      EXPECT_GT(stats.work.allocatorEntries, 0);
      EXPECT_EQ(stats.costWork[KnnPlanner::ENTRY_BITMAP].load(),
                stats.work.selectorBitmap + stats.work.allocatorEntries);
    }
    EXPECT_GT(stats.predictedCost.load(), 0);
    EXPECT_GT(stats.modeledActualCost.load(), 0);
  }
}

TEST_F(KnnQueryTest, emptyAnnIndexUsesNonemptyColumn) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 1), 4);
  for (int i = 0; i < 128; i++) h.index(flatdoc("id", std::to_string(i),
      "embedding_v", std::vector<float>{(float)i, 0, 0, 0}));
  h.commit({"*"});
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  auto aux = reader->segments()[0].getAuxReader("vec.embedding_v");
  ASSERT_NE(aux, nullptr);
  auto* index = ((VectorAuxReader*)aux.get())->getFaissIndex();
  SearchOverridesGuard empty(index->ntotal, KnnQuery::statsForTests);
  index->ntotal = 0;
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  auto req = localReq(h.getSearchEngine());
  configKnn(req->collection("main").topDocs("q"), "embedding_v", {0, 0, 0, 0}, 3);
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"0", "1", "2"}));
  EXPECT_EQ(stats.plannedExact.load(), 1);
  EXPECT_EQ(stats.vectorsScored.load(), 128);
  EXPECT_EQ(stats.scanned.load(), 0);
}

TEST_F(KnnQueryTest, autoCanKeepIvfAndReportsWorkUnits) {
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.plannerCosts, KnnQuery::tuning.routing, KnnQuery::statsForTests);
  KnnQuery::tuning.routing = KnnQuery::Routing::AUTO;
  // Make exact vector scoring expensive, with a bounded terminal pool.
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::EXACT_DIM] = 1000;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(8, 2, 2), 4);
  for (int i = 0; i < 512; i++) h.index(flatdoc("id", std::to_string(i),
      "embedding_v", std::vector<float>{(float)i, 0, 0, 0}));
  h.commit({"*"});
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  auto req = localReq(h.getSearchEngine());
  configKnn(req->collection("main").topDocs("q"), "embedding_v", {0, 0, 0, 0}, 3, 0, 12);
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(stats.plannedIvf.load(), 1);
  EXPECT_EQ(stats.faissIndexCalls.load(), 1);
  EXPECT_EQ(stats.work.coarseDims, 32);
  EXPECT_EQ(stats.work.selectorNone, stats.work.physicalEntries);
  EXPECT_EQ(stats.work.resolveIdentity, 0);
  EXPECT_GT(stats.costWork[KnnPlanner::PQ_SUBCODE].load(), 0);
}

TEST_F(KnnQueryTest, autoMixesExactOverlayAndIvf) {
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.plannerCosts, KnnQuery::statsForTests, KnnQuery::tuning.routing);
  KnnQuery::tuning.routing = KnnQuery::Routing::AUTO;
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::EXACT_DIM] = 1000;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(8, 2, 1), 4);
  for (int segment = 0; segment < 2; segment++) {
    for (int i = 0; i < (segment ? 512 : 128); i++) h.index(flatdoc(
        "id", std::to_string(segment * 1000 + i), "keep_s", segment || i == 0 ? "yes" : "no",
        "embedding_v", std::vector<float>{(float)(segment ? i : 1000 + i), 0, 0, 0}));
    h.commit({"*"});
  }
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), 2u);
  for (auto& seg : reader->segments()) ASSERT_NE(seg.getAuxReader("vec.embedding_v"), nullptr);
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  auto req = localReq(h.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  configKnn(cur, "embedding_v", {0, 0, 0, 0}, 3, 0, 12);
  addMatchFilter(cur, "keep_s", "yes");
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(stats.plannedExact.load(), 1);
  EXPECT_EQ(stats.plannedIvf.load(), 1);
  EXPECT_EQ(stats.faissIndexCalls.load(), 1);
  EXPECT_EQ(stats.work.exactVectors, 1);
  EXPECT_EQ(stats.work.coarseDims, 32);
  EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"1000", "1001", "1002"}));
}

TEST_F(KnnQueryTest, foldedDomainMatchesResolve) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning.selector, KnnQuery::statsForTests);
  for (auto ann : {pqAnn(4, 2, 2), rabitqAnn(4, 4)}) for (int shape : {0, 1, 2, 3}) {
    CollectionHelper h("main");
    h.clear();
    bool multi = shape >= 2, sparse = shape % 2;
    std::string field = multi ? "emb_vs" : "emb_v";
    if (multi) installMultiVecSchema(h.collection(), api::VectorMetric::L2, ann, 4);
    else installVecSchema(h.collection(), api::VectorMetric::L2, ann, 4);
    for (int i = 0; i < 320; i++) {
      auto doc = flatdoc("id", std::to_string(i));
      if (!sparse || i % 4) {
        std::vector<std::vector<float>> values;
        for (int v = 0; v < (multi ? i == 1 ? 40 : 2 : 1); v++)
          values.push_back({(float)i + 0.001f * v, (float)(i % 7), 0, 0});
        if (multi) doc.emplace_back(field, values);
        else doc.emplace_back(field, values[0]);
      }
      h.index(doc);
    }
    h.commit({"*"});
    for (bool deletes : {false, true}) {
      if (deletes) h.deleteByIds({"13", "100"}, UpdateMessage::COMMIT);
      auto reader = h.getIndexWriter()->snapshots.readers.getReader();
      auto& seg = reader->segments()[0];
      ASSERT_NE(nullptr, seg.getAuxReader("vec." + field));
      const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr(field);
      const auto& info = *reader->field(field).at(0);
      VectorReader vr(seg.postingsReader(), info);
      for (int representation : {0, 1, 2}) {
        std::vector<int32_t> members;
        for (int i = 0; i < 320; i++) {
          if (deletes && (i == 13 || i == 100)) continue;
          if (representation == 0 ? i % 79 == 1 : representation == 1 ? i % 4 == 1 : i % 4 != 2)
            members.push_back(i);
        }
        ArrDocSet array(std::vector<int32_t>(members.begin(), members.end()));
        RAMBitDocSet bitmap(320);
        for (int doc : members) bitmap.mutableBits().set(doc);
        DocSet* domain = representation ? (DocSet*)&bitmap : &array;
        std::map<int32_t, float> expected;
        for (auto selector : {KnnPlanner::Selector::RESOLVE, KnnPlanner::Selector::FOLD}) {
          SCOPED_TRACE(::testing::Message() << (int)*ann.codec << shape << deletes << representation << (int)selector);
          KnnQuery::tuning.selector = selector;
          KnnQuery::Stats stats;
          KnnQuery::statsForTests = &stats;
          std::vector<RecordedVectorRound> rounds;
          EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
          MemPool pool;
          Query::Context context(pool, *reader);
          std::vector<float> q{0, 0, 0, 0};
          KnnQuery query(field, type, q, 7, 0, ann.codec == api::VectorAnnDef::Codec::PQ ? 8 : 0, 1);
          auto* weight = query.createWeight(context, Query::NEED_SCORES);
          std::array<DocSet*, 1> domains{domain};
          Query::Weight::PrepareContext prepare(*reader, domains, nullptr, nullptr);
          auto prepared = weight->prepare(prepare);
          std::map<int32_t, float> actual;
          auto* scorer = prepared->createScorer(pool, seg);
          if (scorer) for (int doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
            EXPECT_TRUE(domain->get(doc));
            actual[doc] = scorer->score();
          }
          ASSERT_FALSE(rounds.empty());
          auto* aux = (VectorAuxReader*)seg.getAuxReader("vec." + field).get();
          auto eligible = KnnQuery::countEligible(vr, domain, seg.liveDocs(), seg.maxDoc());
          KnnPlanner::Segment input{.vectors = vr.numVectors(), .liveVectors = vr.numVectors(), .docsWithField = vr.docsWithField(),
              .eligibleDocs = eligible.eligibleDocs, .eligibleVectors = eligible.eligibleVectors,
              .domainSize = domain->card(), .maxDoc = seg.maxDoc(), .dims = vr.dims(), .nlist = aux->getNList(), .pqM = aux->getPqM(),
              .rabitqBits = aux->isRaBitQ() ? aux->getRaBitQBits() : 0,
              .codec = aux->isRaBitQ() ? KnnPlanner::Codec::RABITQ : KnnPlanner::Codec::PQ,
              .l2 = true, .domain = true, .arrayDomain = domain->type == DocSet::ARRAY, .unfiltered = false,
              .sparse = sparse, .multi = multi};
          auto predicted = KnnPlanner::price(input, {}, {});
          EXPECT_EQ(predicted.fixed[KnnPlanner::COARSE_DIM], stats.costWork[KnnPlanner::COARSE_DIM]);
          auto setup = !aux->isRaBitQ() ? KnnPlanner::PQ_LIST_SETUP
              : aux->getRaBitQBits() > 1 ? KnnPlanner::RABITQ_LIST_DIM : KnnPlanner::SCORER_LIST_DIM;
          EXPECT_EQ(predicted.linear[setup] * stats.work.ivfRounds, stats.costWork[setup]);
          if (selector == KnnPlanner::Selector::FOLD && !KnnPlanner::borrowDomain(input)) {
            auto fold = KnnPlanner::foldWork(input);
            for (auto unit : {KnnPlanner::FOLD_DOC, KnnPlanner::FOLD_WORD, KnnPlanner::SPARSE_MAP, KnnPlanner::MULTI_MAP})
              EXPECT_EQ(fold[unit], stats.costWork[unit]) << KnnPlanner::unitNames[unit];
          }
          if (selector == KnnPlanner::Selector::RESOLVE) expected = actual;
          else {
            EXPECT_EQ(expected, actual);
            EXPECT_EQ(0, stats.work.resolveIdentity + stats.work.resolveSelect + stats.work.resolveMono);
            if (representation && shape == 0) {
              EXPECT_EQ((const uint8_t*)bitmap.bits().words, rounds[0].eligibleData);
              EXPECT_EQ(0, stats.work.foldWords);
            } else {
              EXPECT_EQ((vr.numVectors() + 63) / 64, stats.work.foldWords);
              EXPECT_EQ(representation == 2 ? 320 - domain->card() : domain->card(), stats.work.foldDocs);
            }
          }
          if (multi && representation == 2 && ann.codec == api::VectorAnnDef::Codec::PQ) {
            EXPECT_GT(rounds.size(), 1u);
            std::set<int64_t> pooled;
            for (const auto& round : rounds) for (const auto& hit : round.result.hits) pooled.insert(hit.valueRank);
            EXPECT_EQ(stats.foldedEligible.load() - (int64_t)pooled.size(), stats.foldedRemaining.load());
          }
          for (size_t r = 1; r < rounds.size(); r++) {
            const auto& work = rounds[r].result.work;
            EXPECT_EQ(0, work.resolveIdentity + work.resolveSelect + work.resolveMono);
          }
        }
      }
    }
  }
}

TEST_F(KnnQueryTest, borrowedDomainCopiesOnlyForPooledClears) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.selector, KnnQuery::statsForTests);
  KnnQuery::tuning.selector = KnnPlanner::Selector::FOLD;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(16, 2, 2), 4);
  for (int i = 0; i < 160; i++)
    h.index(flatdoc("id", std::to_string(i), "keep_s", i == 0 || i >= 145 ? "yes" : "no",
        "emb_v", std::vector<float>{(float)i + 1, 0, 0, 0}));
  h.commit({"*"});
  std::vector<RecordedVectorRound> rounds;
  EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  auto req = localReq(h.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  configKnn(cur, "emb_v", {0, 0, 0, 0}, 3);
  addMatchFilter(cur, "keep_s", "yes");
  req->execute(false);
  ASSERT_OK(req);
  ASSERT_GT(rounds.size(), 1u);
  EXPECT_NE(nullptr, rounds[0].eligibleData);
  EXPECT_NE(rounds[0].eligibleData, rounds[1].eligibleData);
  EXPECT_EQ(16, rounds[0].eligibleCount);
  EXPECT_LT(rounds[1].eligibleCount, rounds[0].eligibleCount);
  EXPECT_EQ(0, stats.work.foldDocs);
  EXPECT_EQ(3, stats.work.foldWords); // One copy of ceil(160 / 64) words.
  EXPECT_EQ(0, stats.work.resolveIdentity);
  EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"0", "145", "146"}));
}

TEST_F(KnnQueryTest, rabitqSelectorKindsMatchExact) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning.selector, KnnQuery::statsForTests);
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(4, 2), 4);
  for (int i = 0; i < 257; i++)
    h.index(flatdoc("id", std::to_string(i), "keep_s", i % 10 == 0 ? "yes" : "no", "emb_vs",
        std::vector<std::vector<float>>{{(float)i + 1, 0, 0, 0}, {(float)i + 1.25f, 0, 0, 0}}));
  h.commit({"*"});
  for (bool deletes : {false, true}) {
    if (deletes) h.deleteByIds({"0", "250"}, UpdateMessage::COMMIT);
    // None (rankLive under deletes), resolve, owned folded bitmap.
    for (int mode : {0, 1, 2}) for (int refine : {0, 512}) {
      SCOPED_TRACE(::testing::Message() << deletes << '/' << mode << '/' << refine);
      KnnQuery::tuning.selector = mode == 2 ? KnnPlanner::Selector::FOLD : KnnPlanner::Selector::RESOLVE;
      std::vector<std::string> expectedIds;
      std::vector<uint32_t> expectedScores;
      for (bool exact : {true, false}) {
        KnnQuery::Stats stats;
        KnnQuery::statsForTests = &stats;
        auto req = localReq(h.getSearchEngine());
        auto& cur = req->collection("main").topDocs("q");
        configKnn(cur, "emb_vs", {0, 0, 0, 0}, 5, 0, refine, exact, 1);
        if (mode) addMatchFilter(cur, "keep_s", "yes");
        req->execute(false);
        ASSERT_OK(req);
        std::vector<uint32_t> scores;
        for (float score : resultScores(*req)) scores.push_back(std::bit_cast<uint32_t>(score));
        if (exact) { expectedIds = resultIds(*req); expectedScores = scores; }
        else {
          EXPECT_EQ(expectedIds, resultIds(*req));
          EXPECT_EQ(expectedScores, scores);
          EXPECT_EQ(1, stats.plannedIvf);
          EXPECT_EQ(1, stats.rounds);
          EXPECT_EQ(514, stats.work.physicalEntries);
          EXPECT_EQ(mode ? 52 - (deletes ? 4 : 0) : 514 - (deletes ? 4 : 0), stats.work.selectorPasses);
          EXPECT_EQ(mode == 1 ? 514 : 0, stats.work.resolveMono);
          EXPECT_EQ(mode == 2 || (mode == 0 && deletes) ? 514 : 0, stats.work.selectorBitmap);
          EXPECT_EQ(mode == 0 && !deletes ? 514 : 0, stats.work.selectorNone);
        }
      }
    }
  }
}

// Independent scalar definition: float residuals and quantization, then double
// factors and estimates. Scale float error by the terms before cancellation.
struct RaBitQReference {
  std::vector<uint8_t> values;
  double delta, c1, c2, c34, c34Scale, distance = 0, norm = 0;

  RaBitQReference(const std::vector<float>& query, const std::vector<float>& centroid, int32_t qb) {
    std::vector<float> residual(query.size());
    for (size_t i = 0; i < query.size(); i++) {
      residual[i] = query[i] - centroid[i];
      distance += (double)residual[i] * residual[i];
      norm += (double)query[i] * query[i];
    }
    auto [low, high] = std::minmax_element(residual.begin(), residual.end());
    int maxCode = (1 << qb) - 1;
    float step = (*high - *low) / (float)maxCode;
    float scale = step > 0 ? 1.0f / step : 0;
    uint64_t sum = 0;
    for (float r : residual) {
      float x = (r - *low) * scale;
      auto value = (uint8_t)std::clamp(std::floor((double)x + 0.5), 0.0, (double)maxCode);
      values.push_back(value);
      sum += value;
    }
    delta = step;
    double invSqrt = 1 / std::sqrt((double)query.size());
    c1 = 2 * delta * invSqrt;
    c2 = 2 * *low * invSqrt;
    c34 = invSqrt * (delta * sum + query.size() * (double)*low);
    c34Scale = invSqrt * (std::abs(delta * sum) + std::abs(query.size() * (double)*low));
  }
};

static void expectRaBitQFloat(double expected, float actual, double scale) {
  EXPECT_NEAR(expected, actual, 2e-6 * std::max(1.0, scale));
}

// Check each list against our definition exactly, and FAISS within the error
// induced by its SIMD-dependent rounding. Override centroids for degenerate cases.
static void compareRaBitQLists(faiss::IndexIVFRaBitQ& index, const std::vector<float>& query, int32_t qb,
                               RaBitQScorer::Level level,
                               const std::vector<float>* fixedCentroid = nullptr, bool checkFaiss = true) {
  size_t d = (size_t)index.d;
  std::vector<float> centroid(d), rotated;
  std::vector<uint8_t> quantized;
  auto metric = index.rabitq.metric_type;
  bool ip = metric == faiss::METRIC_INNER_PRODUCT;
  RaBitQScorer scorer(index.d, qb, ip, query.data(), level);
  for (size_t list = 0; list < index.nlist; list++) {
    SCOPED_TRACE(list);
    size_t count = std::min(index.invlists->list_size(list), RaBitQScorer::BLOCK_ROWS);
    if (fixedCentroid) centroid = *fixedCentroid;
    else index.quantizer->reconstruct((faiss::idx_t)list, centroid.data());
    std::unique_ptr<faiss::FlatCodesDistanceComputer> computer(
        index.rabitq.get_distance_computer((uint8_t)qb, centroid.data()));
    computer->set_query(query.data());
    auto* dc = dynamic_cast<faiss::RaBitQDistanceComputer*>(computer.get());
    scorer.setList(centroid.data());
    RaBitQReference ref(query, centroid, qb);
    auto faissFactors = faiss::rabitq_utils::compute_query_factors(
        query.data(), d, centroid.data(), (uint8_t)qb, false, metric, rotated, quantized);
    const auto& actual = scorer.listFactors();
    size_t changed = 0;
    for (size_t i = 0; i < d; i++) {
      ASSERT_EQ(ref.values[i], scorer.quantizedValue(i)) << i;
      if (checkFaiss) {
        ASSERT_LE(std::abs((int)quantized[i] - ref.values[i]), 1) << i;
      }
      changed += quantized[i] != ref.values[i];
    }
    if (checkFaiss) {
      EXPECT_LE(changed, (d + 99) / 100); // At most 1%, rounded up for small d.
    }
    for (size_t i = 0; i < ((d + 7) / 8) * 8; i++) for (int32_t p = 0; p < qb; p++)
      ASSERT_EQ(i < d ? (ref.values[i] >> p) & 1 : 0,
          (scorer.planeByte(p, i / 8) >> (i % 8)) & 1) << i << '/' << p;
    expectRaBitQFloat(ref.c1, actual.c1, std::abs(ref.c1));
    expectRaBitQFloat(ref.c2, actual.c2, std::abs(ref.c2));
    expectRaBitQFloat(ref.c34, actual.c34, ref.c34Scale);
    expectRaBitQFloat(ref.distance, actual.queryToCentroidSqr, ref.distance);
    expectRaBitQFloat(std::sqrt(ref.distance), scorer.queryToCentroid(), std::sqrt(ref.distance));
    if (ip) expectRaBitQFloat(ref.norm, actual.queryNormSqr, ref.norm);
    double quantizationError = ref.delta * changed / std::sqrt((double)d);
    if (checkFaiss) {
      expectRaBitQFloat(faissFactors.c1, actual.c1, std::abs(ref.c1));
      expectRaBitQFloat(faissFactors.c2, actual.c2, std::abs(ref.c2));
      // Each changed query value adds at most delta/sqrt(d) to c34, and
      // 2*abs(multiplier)*delta/sqrt(d) to L2 (half that to IP).
      EXPECT_NEAR(faissFactors.c34, actual.c34, quantizationError + 2e-6 * std::max(1.0, ref.c34Scale));
      expectRaBitQFloat(faissFactors.qr_to_c_L2sqr, actual.queryToCentroidSqr, ref.distance);
      expectRaBitQFloat(dc->g_error, scorer.queryToCentroid(), std::sqrt(ref.distance));
      if (ip) expectRaBitQFloat(faissFactors.qr_norm_L2sqr, actual.queryNormSqr, ref.norm);
    }

    faiss::InvertedLists::ScopedCodes codes(index.invlists, list);
    std::vector<uint8_t> onesFactors(index.code_size, 0xff);
    auto check = [&](size_t row, float estimate) {
      const uint8_t* code = codes.get() + row * index.code_size;
      uint64_t dot = 0, popcount = 0;
      for (size_t i = 0; i < d; i++) if ((code[i / 8] >> (i % 8)) & 1) {
        dot += ref.values[i];
        popcount++;
      }
      auto counts = scorer.counts(code);
      ASSERT_EQ(dot, counts.dot);
      ASSERT_EQ(popcount, counts.popcount);
      std::memcpy(onesFactors.data(), code, (d + 7) / 8);
      auto maskedCounts = scorer.counts(onesFactors.data());
      ASSERT_EQ(dot, maskedCounts.dot);
      ASSERT_EQ(popcount, maskedCounts.popcount);
      float base, multiplier;
      std::memcpy(&base, code + (d + 7) / 8, sizeof(float));
      std::memcpy(&multiplier, code + (d + 7) / 8 + sizeof(float), sizeof(float));
      double finalDot = ref.c1 * dot + ref.c2 * popcount - ref.c34;
      double preDist = base + ref.distance - 2 * multiplier * finalDot;
      double expected = ip ? -0.5 * (preDist - ref.norm) : preDist;
      double scale = std::abs(base) + ref.distance + 2 * std::abs(multiplier)
          * (std::abs(ref.c1 * dot) + std::abs(ref.c2 * popcount) + ref.c34Scale) + (ip ? ref.norm : 0);
      if (ip) scale *= 0.5;
      if (checkFaiss) {
        EXPECT_NEAR(dc->distance_to_code_1bit(code), estimate,
            (ip ? 1 : 2) * std::abs(multiplier) * quantizationError + 4e-6 * std::max(1.0, scale));
      }
      expectRaBitQFloat(expected, estimate, scale);
    };
    std::vector<float> distances(count);
    scorer.score(codes.get(), index.code_size, count, distances.data());
    std::vector<uint16_t> rows;
    for (size_t i = 0; i < count; i++) {
      check(i, distances[i]);
      if (i % 3 == 1) rows.push_back((uint16_t)i);
    }
    scorer.score(codes.get(), index.code_size, rows.data(), rows.size(), distances.data());
    for (size_t k = 0; k < rows.size(); k++) check(rows[k], distances[k]);
  }
}

static std::vector<float> rabitqTestVector(std::mt19937& rng, int32_t dims, float bias) {
  std::normal_distribution<float> normal;
  std::vector<float> v((size_t)dims);
  for (auto& x : v) x = normal(rng) + bias;
  return v;
}

TEST_F(KnnQueryTest, rabitqScorerMatchesFaissOnRealOverlays) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  for (auto metric : {api::VectorMetric::L2, api::VectorMetric::IP, api::VectorMetric::COSINE}) {
    for (int32_t dims : {1, 7, 8, 63, 96, 100, 129, 384, 500, 511, 512, 513, 520, 768, 1024, 1030, 1536}) {
      SCOPED_TRACE(::testing::Message() << (int)metric << '/' << dims);
      CollectionHelper h("main");
      h.clear();
      installVecSchema(h.collection(), metric, rabitqAnn(4), dims);
      std::mt19937 rng((uint32_t)dims);
      for (int i = 0; i < 80; i++)
        h.index(flatdoc("id", std::to_string(i), "emb_v", rabitqTestVector(rng, dims, (float)(i % 4))));
      h.commit({"*"});
      auto reader = h.getIndexWriter()->snapshots.readers.getReader();
      ASSERT_EQ(1u, reader->segments().size());
      auto* aux = (VectorAuxReader*)reader->segments()[0].getAuxReader("vec.emb_v").get();
      ASSERT_NE(nullptr, aux);
      auto* index = dynamic_cast<faiss::IndexIVFRaBitQ*>(aux->getFaissIndex());
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(1u, index->rabitq.nb_bits);
      auto query = rabitqTestVector(rng, dims, 0.5f);
      std::vector<float> constant((size_t)dims, 1.5f), nearConstant = query;
      for (auto& x : nearConstant) x -= 1.5f;
      std::vector<float> zero((size_t)dims, 0.0f);
      for (int32_t qb = 1; qb <= 8; qb++) {
        SCOPED_TRACE(qb);
        auto halfStep = zero;
        halfStep[0] = 0.5f;
        if (dims > 1) halfStep[1] = (float)((1 << qb) - 1); // delta = 1.
        for (auto level : RaBitQScorer::supported()) {
          SCOPED_TRACE((int)level);
          compareRaBitQLists(*index, query, qb, level);
          compareRaBitQLists(*index, constant, qb, level, &zero);
          compareRaBitQLists(*index, halfStep, qb, level, &zero);
          // Almost constant residuals amplify FAISS's SIMD cancellation beyond a
          // one-step difference. Check them against our scalar definition.
          compareRaBitQLists(*index, query, qb, level, &nearConstant, false);
          compareRaBitQLists(*index, query, qb, level, &query);
          compareRaBitQLists(*index, zero, qb, level, &zero);
        }
      }
    }
  }
  std::vector<float> ones(8, 1), zeros(8, 0);
  std::array<uint8_t, 9> code{0xff};
  float base = 1, multiplier = std::sqrt(8.0f);
  std::memcpy(code.data() + 1, &base, sizeof(float));
  std::memcpy(code.data() + 5, &multiplier, sizeof(float));
  for (auto level : RaBitQScorer::supported()) {
    SCOPED_TRACE((int)level);
    RaBitQScorer scorer(8, 4, false, ones.data(), level);
    scorer.setList(zeros.data());
    float estimate;
    scorer.score(code.data(), code.size(), 1, &estimate);
    EXPECT_NEAR(-7, estimate, 1e-5); // Negative L2 estimates must retain their order.
  }
}

// The block kernel reads the overlay's blocks and returns the row kernel's
// integer dots and estimates bit for bit; filtered blocks at every density too.
TEST_F(KnnQueryTest, rabitqBlockKernelMatchesRowKernel) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "compares kernels over direct lists";
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  for (auto metric : {api::VectorMetric::L2, api::VectorMetric::IP}) {
    for (int32_t dims : {7, 64, 100, 128, 384, 768, 1536}) {
      SCOPED_TRACE(::testing::Message() << (int)metric << '/' << dims);
      CollectionHelper h("main");
      h.clear();
      h.getIndexWriter()->rabitqBlocks = true;
      installVecSchema(h.collection(), metric, rabitqAnn(4), dims);
      std::mt19937 rng((uint32_t)dims);
      for (int i = 0; i < 300; i++)
        h.index(flatdoc("id", std::to_string(i), "emb_v", rabitqTestVector(rng, dims, (float)(i % 4))));
      h.commit({"*"});
      auto reader = h.getIndexWriter()->snapshots.readers.getReader();
      ASSERT_EQ(1u, reader->segments().size());
      auto* aux = (VectorAuxReader*)reader->segments()[0].getAuxReader("vec.emb_v").get();
      ASSERT_NE(nullptr, aux);
      auto* index = dynamic_cast<faiss::IndexIVFRaBitQ*>(aux->getFaissIndex());
      ASSERT_NE(nullptr, index);
      ASSERT_TRUE(aux->hasBlockLists());
      const auto& lists = aux->getLists();
      ASSERT_TRUE(lists.direct());
      RaBitQBlockLayout layout((size_t)dims);
      ASSERT_EQ(layout.bytes, lists.blockBytes());
      bool ip = metric == api::VectorMetric::IP;
      auto query = rabitqTestVector(rng, dims, 0.5f);
      std::vector<float> centroid((size_t)dims);
      size_t codeSize = index->code_size;
      for (auto level : RaBitQScorer::supported()) for (int32_t qb = 1; qb <= 4; qb++) {
        SCOPED_TRACE(::testing::Message() << (int)level << '/' << qb);
        RaBitQScorer rowScorer(dims, qb, ip, query.data(), level), blockScorer(dims, qb, ip, query.data(), level, true);
        RaBitQScorer lazyScorer(dims, qb, ip, query.data(), level, true);
        for (size_t list = 0; list < index->nlist; list++) {
          size_t count = index->invlists->list_size(list);
          if (count == 0) continue;
          index->quantizer->reconstruct((faiss::idx_t)list, centroid.data());
          rowScorer.setList(centroid.data());
          blockScorer.setList(centroid.data());
          faiss::InvertedLists::ScopedCodes codes(index->invlists, list);
          const uint8_t* listBlocks = lists.list(list, lists.directBytes(list)).blocks;
          ASSERT_EQ(0u, (uintptr_t)listBlocks % VectorAuxListsFooter::BLOCK_ALIGN);
          auto block = [&](size_t row) { return listBlocks + row / RaBitQBlockLayout::ROWS * layout.bytes; };
          for (size_t row = 0; row < count; row++) {
            const uint8_t* code = codes.get() + row * codeSize;
            if (qb == 1) {
              for (size_t i = 0; i < (size_t)dims; i++)
                ASSERT_EQ((code[i / 8] >> (i % 8)) & 1, layout.bit(block(row), row % RaBitQBlockLayout::ROWS, i)) << row << '/' << i;
            }
            uint32_t dots[RaBitQBlockLayout::ROWS];
            blockScorer.blockDots(block(row), dots);
            ASSERT_EQ(rowScorer.counts(code).dot, dots[row % RaBitQBlockLayout::ROWS]) << row;
          }
          std::mt19937 pick((uint32_t)list);
          for (size_t begin = 0; begin < count; begin += RaBitQScorer::BLOCK_ROWS) {
            size_t rows = std::min(count - begin, RaBitQScorer::BLOCK_ROWS);
            const uint8_t* rowCodes = codes.get() + begin * codeSize;
            std::vector<float> expected(RaBitQScorer::BLOCK_ROWS), actual(RaBitQScorer::BLOCK_ROWS);
            rowScorer.score(rowCodes, codeSize, rows, expected.data());
            blockScorer.scoreBlocks(block(begin), rows, actual.data());
            for (size_t k = 0; k < rows; k++)
              ASSERT_EQ(std::bit_cast<uint32_t>(expected[k]), std::bit_cast<uint32_t>(actual[k])) << begin + k;
            // From one row per block to all of them: sparse blocks take the row kernel.
            for (uint32_t keep : {1u, 3u, 8u, 16u, 31u, 32u}) {
              std::vector<uint16_t> selected;
              for (size_t k = 0; k < rows; k++) if (pick() % 32 < keep) selected.push_back((uint16_t)k);
              rowScorer.score(rowCodes, codeSize, selected.data(), selected.size(), expected.data());
              auto work = blockScorer.score(rowCodes, codeSize, block(begin), selected.data(), selected.size(), actual.data());
              size_t blockRows = 0, blocksScored = 0;
              for (size_t i = 0; i < selected.size();) {
                size_t j = i;
                while (j < selected.size() && selected[j] / 32 == selected[i] / 32) j++;
                if (j - i >= RaBitQScorer::blockMinRows(dims)) { blocksScored++; blockRows += j - i; }
                i = j;
              }
              EXPECT_EQ(blocksScored, work.blocks);
              EXPECT_EQ(blockRows, work.rows);
              for (size_t k = 0; k < selected.size(); k++)
                ASSERT_EQ(std::bit_cast<uint32_t>(expected[k]), std::bit_cast<uint32_t>(actual[k])) << keep << '/' << selected[k];
              // A lazily prepared list builds only the tables of the kernels it uses.
              lazyScorer.setList(centroid.data(), RaBitQScorer::LAZY);
              EXPECT_EQ(0, lazyScorer.preparedKernels());
              auto lazyWork = lazyScorer.score(rowCodes, codeSize, block(begin), selected.data(), selected.size(), actual.data());
              EXPECT_EQ(work.blocks, lazyWork.blocks);
              int kernels = (blockRows < selected.size() ? RaBitQScorer::ROW_KERNEL : 0)
                  | (blocksScored ? RaBitQScorer::BLOCK_KERNEL : 0);
              EXPECT_EQ(kernels, lazyScorer.preparedKernels()) << keep;
              for (size_t k = 0; k < selected.size(); k++)
                ASSERT_EQ(std::bit_cast<uint32_t>(expected[k]), std::bit_cast<uint32_t>(actual[k])) << keep << '/' << selected[k];
            }
          }
        }
      }
      EXPECT_FALSE(RaBitQScorer::blockKernel(5));
      EXPECT_EQ(RaBitQScorer::supported().back() == RaBitQScorer::Level::AVX2, RaBitQScorer::blockKernel(4));
    }
  }
}

// At the widest block layout every bit of every code set: the uint16 popcount
// and the u16 row sums of the block kernel reach their largest values and
// still equal the row kernel's counts and estimates.
TEST(RaBitQBlockLayoutTest, widestCodes) {
  constexpr int32_t DIMS = RaBitQBlockLayout::MAX_DIMS;
  EXPECT_TRUE(RaBitQBlockLayout::supports(DIMS));
  EXPECT_FALSE(RaBitQBlockLayout::supports(DIMS + 1));
  EXPECT_FALSE(RaBitQBlockLayout::supports(65535));
  constexpr size_t ROWS = RaBitQBlockLayout::ROWS;
  RaBitQBlockLayout layout(DIMS);
  ASSERT_EQ((size_t)DIMS, layout.codeBytes * 8);
  size_t codeSize = layout.codeBytes + 2 * sizeof(float);
  std::vector<uint8_t> codes(ROWS * codeSize, 0xff), block(layout.bytes);
  for (size_t row = 0; row < ROWS; row++) {
    float factors[2] = {1.0f + (float)row, 0.25f};
    std::memcpy(codes.data() + row * codeSize + layout.codeBytes, factors, sizeof(factors));
  }
  layout.pack(codes.data(), codeSize, ROWS, block.data());
  for (size_t row = 0; row < ROWS; row++) {
    uint16_t popcount;
    std::memcpy(&popcount, block.data() + layout.popcountOffset() + row * sizeof(uint16_t), sizeof(popcount));
    EXPECT_EQ((uint16_t)DIMS, popcount) << row;
  }
  // Every residual but the first quantizes to the top code.
  std::vector<float> query((size_t)DIMS, 1.0f), zero((size_t)DIMS, 0.0f);
  query[0] = 0;
  for (auto level : RaBitQScorer::supported()) for (int32_t qb = 1; qb <= 4; qb++) {
    SCOPED_TRACE(::testing::Message() << (int)level << '/' << qb);
    RaBitQScorer row(DIMS, qb, false, query.data(), level), blocked(DIMS, qb, false, query.data(), level, true);
    row.setList(zero.data());
    blocked.setList(zero.data(), RaBitQScorer::LAZY);
    uint32_t dots[ROWS];
    blocked.blockDots(block.data(), dots);
    auto counts = row.counts(codes.data());
    EXPECT_EQ((uint64_t)(DIMS - 1) * ((1u << qb) - 1), counts.dot);
    EXPECT_EQ((uint64_t)DIMS, counts.popcount);
    alignas(64) float expected[ROWS], actual[ROWS];
    row.score(codes.data(), codeSize, ROWS, expected);
    blocked.scoreBlocks(block.data(), ROWS, actual);
    for (size_t k = 0; k < ROWS; k++) {
      EXPECT_EQ(counts.dot, dots[k]) << k;
      ASSERT_EQ(std::bit_cast<uint32_t>(expected[k]), std::bit_cast<uint32_t>(actual[k])) << k;
    }
  }
}

// counts() prepares the row kernel's planes of the current list, which a lazy
// setList() leaves unbuilt.
TEST(RaBitQBlockLayoutTest, countsAfterLazyList) {
  constexpr int32_t DIMS = 100;
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0, 1);
  std::vector<float> query(DIMS), first(DIMS), second(DIMS);
  for (auto* v : {&query, &first, &second}) for (auto& x : *v) x = normal(rng);
  std::vector<uint8_t> code((DIMS + 7) / 8 + 2 * sizeof(float));
  for (auto& b : code) b = (uint8_t)rng();
  for (auto level : RaBitQScorer::supported()) for (int32_t qb : {1, 4, 6}) {
    SCOPED_TRACE(::testing::Message() << (int)level << '/' << qb);
    RaBitQScorer fresh(DIMS, qb, false, query.data(), level, true), reused(DIMS, qb, false, query.data(), level, true);
    fresh.setList(second.data());
    reused.setList(first.data());
    reused.setList(second.data(), RaBitQScorer::LAZY);
    EXPECT_EQ(fresh.counts(code.data()).dot, reused.counts(code.data()).dot);
    EXPECT_EQ(fresh.planeByte(0, 0), reused.planeByte(0, 0));
  }
}

// An overlay holds blocks where this machine scans them, or as the writer is
// told, and answers alike without them from about half the bytes.
TEST_F(KnnQueryTest, rabitqBlocksAreWrittenWhereUsed) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  constexpr int32_t DIMS = 768;
  std::vector<std::string> ids[3];
  std::vector<float> scores[3];
  uint64_t bytes[3];
  const std::optional<bool> settings[3] = {true, false, std::nullopt};
  for (int arm = 0; arm < 3; arm++) {
    CollectionHelper h("main");
    h.clear();
    h.getIndexWriter()->rabitqBlocks = settings[arm];
    installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(4), DIMS);
    std::mt19937 rng(5);
    for (int i = 0; i < 1200; i++)
      h.index(flatdoc("id", std::to_string(i), "emb_v", rabitqTestVector(rng, DIMS, (float)(i % 4))));
    h.commit({"*"});
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    auto* aux = (VectorAuxReader*)reader->segments()[0].getAuxReader("vec.emb_v").get();
    ASSERT_NE(nullptr, aux);
    ASSERT_NE(nullptr, aux->getFaissIndex());
    EXPECT_EQ(settings[arm].value_or(RaBitQScorer::blockKernel(4)), aux->hasBlockLists());
    bytes[arm] = aux->getLists().bytesOf(0, aux->getLists().nlist);
    auto req = localReq(h.getSearchEngine());
    configKnn(req->collection("main").topDocs("q"), "emb_v", rabitqTestVector(rng, DIMS, 1.0f), 10, 16, 0);
    req->execute(false);
    ASSERT_OK(req);
    ids[arm] = resultIds(*req);
    scores[arm] = resultScores(*req);
  }
  EXPECT_EQ(10u, ids[0].size());
  EXPECT_LT(bytes[1] * 10, bytes[0] * 6);
  for (int arm : {1, 2}) {
    EXPECT_EQ(ids[0], ids[arm]);
    EXPECT_EQ(scores[0], scores[arm]);
  }
}

// The block layout changes no result: ids, scores and selector work equal the
// row kernel's, unfiltered and filtered, from dense to sparse selections.
TEST_F(KnnQueryTest, rabitqBlockScanMatchesRowKernel) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::rowRaBitQKernel, KnnQuery::tuning.selector,
                             RaBitQScorer::blockMinRowsOverride);
  for (auto metric : {api::VectorMetric::L2, api::VectorMetric::IP}) for (int32_t dims : {100, 768}) {
    CollectionHelper h("main");
    h.clear();
    h.getIndexWriter()->rabitqBlocks = true;
    installVecSchema(h.collection(), metric, rabitqAnn(4), dims);
    std::mt19937 rng((uint32_t)dims);
    for (int i = 0; i < 1200; i++)
      h.index(flatdoc("id", std::to_string(i), "keep_s", i % 3 == 0 ? "yes" : "no", "rare_s", i % 37 == 0 ? "yes" : "no",
                      "emb_v", rabitqTestVector(rng, dims, (float)(i % 4))));
    h.commit({"*"});
    auto query = rabitqTestVector(rng, dims, 1.0f);
    for (bool deletes : {false, true}) {
      if (deletes) h.deleteByIds({"0", "6", "900"}, UpdateMessage::COMMIT);
      // The measured threshold, and one low enough that filtered lists mix both kernels.
      for (size_t minRows : {(size_t)0, (size_t)11}) for (int mode : {0, 1, 2, 3}) for (int refine : {0, 40}) {
        SCOPED_TRACE(::testing::Message() << (int)metric << '/' << dims << '/' << deletes << '/' << minRows << '/' << mode << '/' << refine);
        RaBitQScorer::blockMinRowsOverride = minRows;
        KnnQuery::tuning.selector = mode == 2 ? KnnPlanner::Selector::FOLD : KnnPlanner::Selector::RESOLVE;
        std::vector<std::string> ids[2];
        std::vector<uint32_t> scores[2];
        KnnQuery::Stats stats[2];
        for (int kernel : {0, 1}) {
          KnnQuery::rowRaBitQKernel = kernel == 1;
          KnnQuery::statsForTests = &stats[kernel];
          auto req = localReq(h.getSearchEngine());
          auto& cur = req->collection("main").topDocs("q");
          configKnn(cur, "emb_v", query, 10, 16, refine);
          if (mode == 1 || mode == 2) addMatchFilter(cur, "keep_s", "yes");
          if (mode == 3) addMatchFilter(cur, "rare_s", "yes");
          req->execute(false);
          ASSERT_OK(req);
          ids[kernel] = resultIds(*req);
          for (float score : resultScores(*req)) scores[kernel].push_back(std::bit_cast<uint32_t>(score));
        }
        EXPECT_FALSE(ids[0].empty());
        EXPECT_EQ(ids[1], ids[0]);
        EXPECT_EQ(scores[1], scores[0]);
        for (auto field : {&VectorSearchWork::oneBitScores, &VectorSearchWork::physicalEntries, &VectorSearchWork::selectorPasses,
                           &VectorSearchWork::listSetups, &VectorSearchWork::seedReads, &VectorSearchWork::remainingReads})
          EXPECT_EQ(stats[1].work.*field, stats[0].work.*field);
        EXPECT_EQ(0, stats[1].work.blockRows);
        EXPECT_LE(stats[0].work.blockScores, stats[0].work.oneBitScores);
        EXPECT_GE(stats[0].work.blockRows, stats[0].work.blockScores);
        // Unfiltered lists take the block kernel; one row in 37 mostly the row kernel.
        if (!RaBitQScorer::blockKernel(4)) {
          EXPECT_EQ(0, stats[0].work.blockRows);
        } else if (mode == 0) {
          EXPECT_GT(stats[0].work.blockScores, stats[0].work.oneBitScores / 2);
        } else if (mode == 3) {
          EXPECT_LT(stats[0].work.blockScores, stats[0].work.oneBitScores / 2);
        } else if (minRows != 0) {
          // One row in 3 puts about 11 rows in a block: some reach 11, some not.
          EXPECT_GT(stats[0].work.blockScores, 0);
          EXPECT_LT(stats[0].work.blockScores, stats[0].work.oneBitScores);
        }
      }
    }
  }
}

// One request through both kernels, on every selector and result path.
TEST_F(KnnQueryTest, rabitqScorerScanMatchesFaissComputer) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::forceFaissRaBitQ, KnnQuery::tuning.selector);
  // Code bits 2 and 4 take the scorer for the 1-bit gate and FAISS for the
  // full score of its survivors; 2 is the automatic width below 384 dims.
  for (auto metric : {api::VectorMetric::L2, api::VectorMetric::IP}) for (int32_t dims : {100, 384})
      for (int32_t bits : {1, 2, 4}) {
    CollectionHelper h("main");
    h.clear();
    installVecSchema(h.collection(), metric, rabitqAnn(4, bits), dims);
    std::mt19937 rng((uint32_t)dims);
    for (int i = 0; i < 1200; i++)
      h.index(flatdoc("id", std::to_string(i), "keep_s", i % 3 == 0 ? "yes" : "no",
                      "emb_v", rabitqTestVector(rng, dims, (float)(i % 4))));
    h.commit({"*"});
    auto query = rabitqTestVector(rng, dims, 1.0f);
    for (bool deletes : {false, true}) {
      if (deletes) h.deleteByIds({"0", "6", "900"}, UpdateMessage::COMMIT);
      // No selector or rank liveness, resolve, folded bitmap; interval and bounded.
      for (int mode : {0, 1, 2}) for (int refine : {0, 40}) {
        SCOPED_TRACE(::testing::Message() << (int)metric << '/' << dims << '/' << bits << '/' << deletes << '/' << mode
                                          << '/' << refine);
        KnnQuery::tuning.selector = mode == 2 ? KnnPlanner::Selector::FOLD : KnnPlanner::Selector::RESOLVE;
        std::vector<std::string> ids[2];
        std::vector<uint32_t> scores[2];
        KnnQuery::Stats stats[2];
        for (int kernel : {0, 1}) {
          KnnQuery::forceFaissRaBitQ = kernel == 1;
          KnnQuery::statsForTests = &stats[kernel];
          auto req = localReq(h.getSearchEngine());
          auto& cur = req->collection("main").topDocs("q");
          configKnn(cur, "emb_v", query, 10, 16, refine);
          if (mode) addMatchFilter(cur, "keep_s", "yes");
          req->execute(false);
          ASSERT_OK(req);
          ids[kernel] = resultIds(*req);
          for (float score : resultScores(*req)) scores[kernel].push_back(std::bit_cast<uint32_t>(score));
        }
        EXPECT_FALSE(ids[0].empty());
        ASSERT_EQ(ids[1].size(), ids[0].size());
        // Approximate cuts can swap near-tie ids. Terminal scores for the same
        // id must still be bit equal, wherever it occurs in the other ranking.
        // The 1e-5 relative near-tie allowance is specific to this fixture.
        for (size_t i = 0; i < ids[0].size(); i++) {
          auto found = std::find(ids[1].begin(), ids[1].end(), ids[0][i]);
          if (found != ids[1].end()) {
            EXPECT_EQ(scores[0][i], scores[1][(size_t)(found - ids[1].begin())]);
          }
          float a = std::bit_cast<float>(scores[0][i]), b = std::bit_cast<float>(scores[1][i]);
          EXPECT_NEAR(a, b, 1e-5f * std::max(std::abs(a), std::abs(b)));
        }
        EXPECT_GT(stats[0].work.oneBitScores, 0);
        EXPECT_GT(stats[0].work.listSetups, 0);
        for (auto field : {&VectorSearchWork::oneBitScores, &VectorSearchWork::physicalEntries, &VectorSearchWork::selectorPasses,
                           &VectorSearchWork::resolveIdentity, &VectorSearchWork::selectorBitmap, &VectorSearchWork::selectorNone,
                           &VectorSearchWork::bitProbes, &VectorSearchWork::listSetups})
          EXPECT_EQ(stats[1].work.*field, stats[0].work.*field);
        // Each kernel's 1-bit estimates gate the full scores: every scanned
        // code is rejected or scored in full, and some are rejected. The two
        // counts differ by the rows whose estimates straddle the gate.
        for (const auto& stat : stats) {
          EXPECT_EQ(bits > 1 ? stat.work.oneBitScores : 0, stat.work.gateRejections + stat.work.extraBitScores);
          EXPECT_EQ(bits > 1, stat.work.extraBitScores > 0);
          EXPECT_EQ(bits > 1, stat.work.gateRejections > 0);
        }
        EXPECT_NEAR((double)stats[1].work.extraBitScores, (double)stats[0].work.extraBitScores,
                    0.02 * (double)stats[0].work.oneBitScores);
        // Scan/selector work is fixed by coverage; interval seed/remaining
        // reads depend on approximate cuts and may change by a few candidates.
        for (const auto& stat : stats) {
          int64_t reads = stat.work.seedReads + stat.work.remainingReads;
          EXPECT_GE(reads, (int64_t)ids[0].size());
          EXPECT_LE(reads, stat.work.selectorPasses);
        }
      }
    }
  }
}

TEST_F(KnnQueryTest, completionRecoversUnpooledMaximumBeyondCandidateCap) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests, KnnQuery::maxKnnCandidates);
  KnnQuery::tuning.completion = KnnQuery::Completion::FORCE;
  KnnQuery::maxKnnCandidates = 1;
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 128; i++)
    h.index(flatdoc("id", std::to_string(i), "emb_vs", std::vector<std::vector<float>>{
        {(float)i + 1.05f, 0, 0, 0}, {(float)i + 1, 0, 0, 0}}));
  h.commit({"*"});
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  std::vector<RecordedVectorRound> rounds;
  EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
  auto* req = makeKnnReq(*luxirNode, "emb_vs", {0, 0, 0, 0}, 3, 0, 1, false, 1);
  req->execute();
  EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"0", "1", "2"}));
  EXPECT_NEAR(resultScores(*req)[0], 0.5f, 1e-6);
  req->done();
  ASSERT_EQ(2u, rounds.size());
  ASSERT_EQ(1u, rounds[0].result.hits.size());
  EXPECT_EQ(0, rounds[0].result.hits[0].valueRank); // The second value is the true maximum.
  EXPECT_EQ(VectorSearchRound::COMPLETION, rounds[1].kind);
  EXPECT_EQ(0, rounds[1].result.work.physicalEntries);
  EXPECT_EQ(256, stats.vectorsScored.load());
  EXPECT_EQ(1, stats.switches.load());
}

TEST_F(KnnQueryTest, completionPricesFoldedMultiValuedEligibility) {
  // Heavy docs hold 8 vectors, light docs 1: a bitset filter on heavy docs is
  // estimated at the average multiplicity (4.5) until the round-one fold.
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests);
  KnnQuery::tuning.completion = KnnQuery::Completion::FORCE;
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 4096; i++) {
    bool heavy = i % 2 == 0;
    std::vector<std::vector<float>> vectors;
    for (int j = 0; j < (heavy ? 8 : 1); j++) vectors.push_back({(float)i + 1 + j * 0.01f, 0, 0, 0});
    h.index(flatdoc("id", std::to_string(i), "heavy_s", heavy ? "yes" : "no", "emb_vs", vectors));
  }
  h.commit({"*"});
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  auto req = localReq(h.getSearchEngine());
  req->collection("main").profile();
  auto& cur = req->topDocs("q");
  configKnn(cur, "emb_vs", {0, 0, 0, 0}, 3);
  addMatchFilter(cur, "heavy_s", "yes");
  req->execute(false);
  ASSERT_OK(req);
  const auto& piece = req->responses.back()->proto.profile->ops.at(0).pieces.at(0);
  EXPECT_EQ(9216, profileNumber(piece, "eligible_vectors")); // Actual: 2048 * 8 = 16384.
  EXPECT_EQ(16384 * 4, profileNumber(piece, "exact_dims")); // Completion scored the actual count.
  auto planned = profileNumber(piece, "exact_cost");
  ASSERT_TRUE(planned);
  ASSERT_EQ(1u, stats.completions.size());
  // Completion prices exact scoring at the folded count; only that term depends on it.
  double perVector = 4 * KnnPlanner::Costs::ENCODING_DIM_COST[0][(size_t)VectorEncoding::F32]
      * KnnQuery::tuning.plannerCosts.units[KnnPlanner::EXACT_DIM];
  EXPECT_DOUBLE_EQ(*planned + (16384 - 9216) * perVector, stats.completions[0].exact);
}

TEST_F(KnnQueryTest, forcedCompletionMatchesExactAcrossSegments) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests);
  for (auto ann : {pqAnn(8, 2, 2), rabitqAnn(8), rabitqAnn(8, 4)}) for (bool multi : {false, true}) {
    CollectionHelper h("main");
    h.clear();
    h.getIndexWriter()->setMergeFactor(100);
    std::string field = multi ? "emb_vs" : "emb_v";
    if (multi) installMultiVecSchema(h.collection(), api::VectorMetric::L2, ann, 4);
    else installVecSchema(h.collection(), api::VectorMetric::L2, ann, 4);
    for (int seg = 0; seg < 3; seg++) {
      for (int i = 0; i < 256; i++) {
        int id = seg * 256 + i;
        auto doc = flatdoc("id", std::to_string(id), "keep_s", id % 3 ? "yes" : "no");
        if (id % 5) {
          std::vector<float> v{(float)(id + 1), (float)(id % 11), 0, 0};
          if (multi) doc.emplace_back(field, std::vector<std::vector<float>>{v, {v[0] + 0.5f, 1, 0, 0}});
          else doc.emplace_back(field, v);
        }
        h.index(doc);
      }
      if (seg < 2) h.commit({"*"}); else h.commit(); // Include a flat slot.
    }
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(3u, reader->segments().size());
    for (int seg = 0; seg < 2; seg++) ASSERT_NE(nullptr, reader->segments()[seg].getAuxReader("vec." + field));
    ASSERT_EQ(nullptr, reader->segments()[2].getAuxReader("vec." + field));
    h.deleteByIds({"1", "257"}, UpdateMessage::COMMIT);
    for (bool filter : {false, true}) for (int parallel : {1, -1}) {
      std::vector<std::string> expected;
      std::vector<float> scores;
      for (bool exact : {true, false}) {
        KnnQuery::Stats stats;
        KnnQuery::statsForTests = &stats;
        KnnQuery::tuning.completion = KnnQuery::Completion::FORCE;
        auto req = localReq(h.getSearchEngine());
        req->collection("main").profile();
        auto& cur = req->collection("main").topDocs("q");
        configKnn(cur, field, {0, 0, 0, 0}, 7, 0, 0, exact);
        if (filter) addMatchFilter(cur, "keep_s", "yes");
        req->execute(parallel);
        ASSERT_OK(req);
        ASSERT_TRUE(req->responses.back()->proto.profile.has_value());
        const auto& ops = req->responses.back()->proto.profile->ops;
        ASSERT_EQ(1u, ops.size());
        ASSERT_EQ(3u, ops[0].pieces.size());
        int queryLines = 0;
        bool firstIvf = true;
        for (const auto& piece : ops[0].pieces) {
          for (auto detail : piece.details) queryLines += detail.starts_with("reference_nlist=");
          bool ranIvf = stats.segmentWork[(size_t)piece.segment].ivfRounds > 0;
          auto reference = profileNumber(piece, "reference_nlist");
          auto initial = profileNumber(piece, "initial_nprobe");
          auto nlist = profileNumber(piece, "segment_nlist");
          auto probed = profileNumber(piece, "lists_probed");
          if (ranIvf && std::exchange(firstIvf, false)) {
            ASSERT_TRUE(reference); ASSERT_TRUE(initial);
            EXPECT_NEAR(stats.initialBudget.load() * *reference, *initial, 1e-4);
          } else {
            EXPECT_FALSE(reference); EXPECT_FALSE(initial);
          }
          if (ranIvf) {
            ASSERT_TRUE(nlist); ASSERT_TRUE(probed);
            EXPECT_GT(*probed, 0);
            EXPECT_LE(*probed, *nlist);
          } else {
            EXPECT_FALSE(nlist); EXPECT_FALSE(probed);
          }
        }
        EXPECT_EQ(exact ? 0 : 1, queryLines);
        EXPECT_EQ(exact ? 0 : 1, stats.costWork[KnnPlanner::IVF_REQUEST]);
        if (exact) { expected = resultIds(*req); scores = resultScores(*req); }
        else {
          EXPECT_EQ(expected, resultIds(*req)); EXPECT_EQ(scores, resultScores(*req));
          ASSERT_EQ(2u, stats.completions.size()) << "ivf=" << stats.plannedIvf << " shape=" << multi << " codec=" << (int)*ann.codec;
          for (const auto& event : stats.completions) {
            EXPECT_EQ(1, event.round);
            EXPECT_EQ(event.entries, stats.segmentWork[(size_t)event.segment].physicalEntries);
            EXPECT_EQ(event.ivfRounds, stats.segmentWork[(size_t)event.segment].ivfRounds);
            EXPECT_GT(stats.segmentWork[(size_t)event.segment].exactVectors, 0);
          }
        }
      }
    }
  }
}

// A query whose 1-bit intervals barely separate leaves too many survivors to
// read; the terminal check replaces the IVF arm with an exact scan. An
// in-distribution query keeps the IVF arm, and the repriced terminal estimate
// tracks the reads in both cases.
TEST_F(KnnQueryTest, terminalCompletionOnLowContrastQueries) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests);
  KnnQuery::tuning.completion = KnnQuery::Completion::AUTO;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(8), 64);
  std::mt19937 rng(11);
  std::normal_distribution<float> normal;
  std::vector<std::vector<float>> vectors;
  for (int i = 0; i < 1500; i++) {
    std::vector<float> v(64);
    for (auto& x : v) x = normal(rng);
    h.index(flatdoc("id", std::to_string(i), "emb_v", v));
    vectors.push_back(std::move(v));
  }
  h.commit({"*"});
  int32_t maxParallel = 0;
  auto run = [&](const std::vector<float>& q, bool exact, KnnQuery::Stats* stats, int k = 10) {
    KnnQuery::statsForTests = stats;
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, "emb_v", q, k, 0, 0, exact);
    req->execute(maxParallel);
    EXPECT_OK(req);
    return resultIds(*req);
  };
  // A random point in the data's own distribution has no near neighbors.
  std::vector<float> lowContrast(64);
  for (auto& x : lowContrast) x = normal(rng);
  auto near = vectors[7];
  near[0] += 0.01f;
  for (int32_t mode : {0, 1, -1}) {
    SCOPED_TRACE(::testing::Message() << "max_parallel=" << mode);
    maxParallel = mode;
    KnnQuery::tuning.completion = KnnQuery::Completion::AUTO;
    KnnQuery::Stats low;
    auto lowIds = run(lowContrast, false, &low);
    EXPECT_EQ(lowIds, run(lowContrast, true, nullptr));
    ASSERT_EQ(1u, low.completions.size());
    EXPECT_STREQ("terminal", low.completions[0].reason);
    EXPECT_EQ(0, low.terminalReads.load()) << "a completed segment's interval records are superseded";

    auto within3x = [](const KnnQuery::Stats& stats) {
      double reads = (double)stats.terminalReads.load(), predicted = stats.predictedTerminalReads.load();
      ASSERT_GT(reads, 0);
      EXPECT_LT(predicted, 3 * reads);
      EXPECT_GT(predicted, reads / 3);
    };
    // Without the switch the estimate must track the expensive reads too.
    KnnQuery::tuning.completion = KnnQuery::Completion::OFF;
    KnnQuery::Stats kept;
    run(lowContrast, false, &kept);
    within3x(kept);
    KnnQuery::tuning.completion = KnnQuery::Completion::AUTO;

    // A k-th neighbor this close leaves almost no overlapping intervals.
    KnnQuery::Stats high;
    auto highIds = run(near, false, &high, 1);
    ASSERT_EQ(highIds.size(), 1u);
    EXPECT_EQ(highIds[0], "7");
    EXPECT_EQ(0u, high.completions.size());
    within3x(high);
  }
}

TEST_F(KnnQueryTest, runtimeCompletionDistinguishesFarAndIndependentFilters) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests, KnnQuery::tuning.plannerCosts);
  // Scan-side completion only: terminal reads on this tiny corpus always
  // price above an exact scan of its 4-d vectors.
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::TERMINAL_READ] = 0;
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::TERMINAL_DIM] = 0;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(16, 4), 4);
  for (int i = 0; i < 512; i++)
    h.index(flatdoc("id", std::to_string(i), "far_s", i >= 460 ? "yes" : "no",
        "independent_s", i % 10 == 0 ? "yes" : "no", "emb_v", std::vector<float>{(float)i + 1, 0, 0, 0}));
  h.commit({"*"});
  for (std::string filter : {"far_s", "independent_s", ""}) for (int nprobe : {0, 1}) {
    KnnQuery::tuning.completion = KnnQuery::Completion::AUTO;
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(h.getSearchEngine());
    req->collection("main").profile();
    auto& cur = req->topDocs("q");
    configKnn(cur, "emb_v", {0, 0, 0, 0}, 3, nprobe);
    if (!filter.empty()) addMatchFilter(cur, filter, "yes");
    req->execute(false);
    ASSERT_OK(req);
    if (filter == "far_s" && !nprobe) {
      ASSERT_EQ(1u, stats.completions.size());
      EXPECT_EQ(1, stats.completions[0].round);
      EXPECT_STREQ("marginal", stats.completions[0].reason);
      EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"460", "461", "462"}));
      bool diagnosed = false;
      for (const auto& op : req->responses.back()->proto.profile->ops) for (const auto& piece : op.pieces)
        for (auto detail : piece.details) diagnosed |= detail.find("completion_round=1;") != std::string_view::npos;
      EXPECT_TRUE(diagnosed);
    } else EXPECT_EQ(0, stats.switches.load()) << filter << nprobe;
  }
}

TEST_F(KnnQueryTest, deletedMultiValuedDocDoesNotCauseUnderfillWarning) {
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2);
  for (std::string id : {"a", "b"})
    h.index(flatdoc("id", id, "emb_vs", std::vector<std::vector<float>>{{1, 0}, {0, 1}}));
  h.index(flatdoc("id", "c"));
  h.commit({"*"});
  h.deleteByIds({"b"}, UpdateMessage::COMMIT);

  auto req = localReq(h.getSearchEngine());
  configKnn(req->topDocs("q"), "emb_vs", {1, 0}, 2, 0, 0, true);
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ((std::vector<std::string>{"a"}), resultIds(*req));
  EXPECT_TRUE(req->respWarnings().empty());
}

TEST_F(KnnQueryTest, explicitNprobeUnderfillWarns) {
  // An explicit nprobe caps breadth, and the matching docs are outside the probed lists.
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(16, 4), 4);
  for (int i = 0; i < 512; i++)
    h.index(flatdoc("id", std::to_string(i), "far_s", i >= 460 ? "yes" : "no",
        "emb_v", std::vector<float>{(float)i + 1, 0, 0, 0}));
  h.commit({"*"});
  auto req = localReq(h.getSearchEngine());
  auto& cur = req->topDocs("q");
  configKnn(cur, "emb_v", {0, 0, 0, 0}, 3, 1);
  addMatchFilter(cur, "far_s", "yes");
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ(0u, resultIds(*req).size()); // k=3; 52 docs match the filter.
  const auto& warnings = req->responses.back()->proto.warnings;
  ASSERT_EQ(1u, warnings.size());
  EXPECT_EQ("knn_underfill", warnings[0].code);
  EXPECT_EQ("field 'emb_v': returned 0 of k=3 docs; eligible_docs=52; nprobe_pinned=true", warnings[0].message);

  auto scoped = localReq(h.getSearchEngine());
  std::string knn = R"({"knn":{"field":"emb_v","query":[0,0,0,0],"k":3,"ivf":{"nprobe":1}}})";
  parseQueryRequest(R"({"query":"far_s:yes","ops":{
    "a":{"domain":{"filter":[)" + knn + R"(]},"top_docs":{"count_limit":-1}},
    "b":{"domain":{"filter":[)" + knn + R"(,"far_s:yes"]},"top_docs":{"count_limit":-1}}}})",
    scoped->rawRequest(), scoped->mr);
  scoped->execute(1);
  ASSERT_OK(scoped);
  ASSERT_EQ(1u, scoped->respWarnings().size());
  EXPECT_EQ(warnings[0].message, scoped->respWarnings()[0].message);
}

TEST_F(KnnQueryTest, readerStableFiltersReplayPrepareWarnings) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(16, 4), 4);
  FilterCacheConfig config;
  config.minSegmentDocs = 0;
  config.admissionThreshold = 1;
  auto cache = std::make_shared<FilterCache>(config);
  h.getIndexWriter()->snapshots.readers.filterCache = cache;
  for (int i = 0; i < 512; ++i)
    h.index(flatdoc("id", std::to_string(i), "tag_s", "yes",
        "emb_v", std::vector<float>{(float)i + 1, 0, 0, 0}));
  h.commit({"*"});

  auto run = [&](int k, bool countParent = false) {
    auto req = localReq(h.getSearchEngine());
    auto& top = req->topDocs("q").countLimit();
    auto& mr = top.mr();
    auto knn = qb::knn(mr, "emb_v", {0, 0, 0, 0}, k, 1);
    if (countParent) {
      top.limit(0).rawQuery() = qb::boolean(mr, {qb::match(mr, "tag_s", "yes")}, {}, {}, {knn});
    } else {
      top.allQuery().getScores().filter(knn);
    }
    req->execute(false);
    EXPECT_OK(req);
    std::vector<std::string> messages;
    for (const auto& warning : req->respWarnings()) {
      EXPECT_EQ("knn_underfill", warning.code);
      messages.emplace_back(warning.message);
    }
    return messages;
  };

  auto warnings = run(256);
  ASSERT_EQ(1u, warnings.size());
  auto hits = cache->counters().readerStableHits;
  auto prepares = KnnQuery::prepareCallsForTests.load();
  EXPECT_EQ(warnings, run(256));
  EXPECT_GT(cache->counters().readerStableHits, hits);
  hits = cache->counters().readerStableHits;
  auto inherited = localReq(h.getSearchEngine());
  parseQueryRequest(R"({"query":"tag_s:yes","ops":{"a":{"domain":{"filter":[
    {"knn":{"field":"emb_v","query":[0,0,0,0],"k":256,"ivf":{"nprobe":1}}}]},"top_docs":{}}}})",
    inherited->rawRequest(), inherited->mr);
  inherited->execute(1);
  ASSERT_OK(inherited);
  ASSERT_EQ(1u, inherited->respWarnings().size());
  EXPECT_EQ(warnings[0], inherited->respWarnings()[0].message);
  EXPECT_GT(cache->counters().readerStableHits, hits);

  // Build the parent from the resident child, then serve the parent's whole count.
  auto before = cache->counters();
  EXPECT_EQ(warnings, run(256, true));
  EXPECT_GT(cache->counters().builds, before.builds);
  EXPECT_GT(cache->counters().readerStableHits, before.readerStableHits);
  hits = cache->counters().readerStableHits;
  {
    SkipStatsScope stats;
    EXPECT_EQ(warnings, run(256, true));
    EXPECT_EQ(1, SkipStats::cacheFirstMembershipWeightSkips);
  }
  EXPECT_GT(cache->counters().readerStableHits, hits);
  EXPECT_EQ(prepares, KnnQuery::prepareCallsForTests.load());

  EXPECT_TRUE(run(1).empty());
  hits = cache->counters().readerStableHits;
  EXPECT_TRUE(run(1).empty());
  EXPECT_GT(cache->counters().readerStableHits, hits);
  EXPECT_NO_THROW(cache->validateForTest());
}

TEST_F(KnnQueryTest, pinnedNprobeIgnoresEarlierRankLivenessBuild) {
  ForceIvfGuard routing;
  IvfTestGuard ivf;
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(32, 2, 2), 4);
  for (std::string segment : {"a", "b"}) {
    int count = segment == "a" ? 256 : 32;
    for (int i = 0; i < count; i++)
      h.index(flatdoc("id", segment + std::to_string(i), "segment_s", segment,
          "emb_vs", std::vector<std::vector<float>>{{(float)i + 1, 0, 0, 0}}));
    if (segment == "b") {
      std::vector<std::vector<float>> values;
      for (int i = 0; i < 4096; i++) values.push_back({(float)i + 1, 0, 0, 0});
      h.index(flatdoc("id", "heavy", "segment_s", segment, "emb_vs", values));
    }
    h.commit({"*"});
  }
  h.deleteByIds({"heavy"}, UpdateMessage::COMMIT);
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());

  auto search = [&](std::string_view segment) {
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->collection("main").profile().topDocs("q");
    configKnn(cur, "emb_vs", {0, 0, 0, 0}, 100, 4);
    cur.limit(-1);
    addMatchFilter(cur, "segment_s", segment);
    req->execute(reader, false);
    EXPECT_OK(req);
    std::optional<double> reference;
    if (req->ok() && req->responses.back()->proto.profile) {
      for (const auto& op : req->responses.back()->proto.profile->ops)
        for (const auto& piece : op.pieces)
          if (auto n = profileNumber(piece, "reference_nlist")) reference = n;
    }
    EXPECT_TRUE(reference.has_value());
    return std::pair(resultIds(*req), reference);
  };
  auto cold = search("a");
  EXPECT_FALSE(search("b").first.empty());
  EXPECT_EQ(cold, search("a"));
}

TEST_F(KnnQueryTest, profileReportsInitialNprobeAndDistinctLists) {
  ForceIvfGuard forceIvf;
  IvfTestGuard guard(/*minTraining=*/16);
  SearchOverridesGuard saved(KnnQuery::statsForTests);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 160; i++) {
    float x = (float)i;
    h.index(flatdoc("id", std::to_string(i), "embedding_v", std::vector<float>{x, x * 0.01f, x * 0.02f, x * 0.03f}));
  }
  h.commit({"*"});
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto auxReader = reader->segments()[0].getAuxReader("vec.embedding_v");
  ASSERT_NE(auxReader, nullptr);
  auto* aux = (VectorAuxReader*)auxReader.get();

  struct Case { int32_t nprobe; float minScanFraction; bool exact; };
  for (auto c : {Case{2, 0, false}, Case{0, 0, false}, Case{2, 0.5f, false}, Case{0, 0, true}}) {
    SCOPED_TRACE(std::format("nprobe={} min_scan_fraction={} exact={}", c.nprobe, c.minScanFraction, c.exact));
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(h.getSearchEngine());
    req->collection("main").profile();
    configKnn(req->topDocs("q"), "embedding_v", {0, 0, 0, 0}, 3, c.nprobe, 0, c.exact, c.minScanFraction);
    req->execute();
    ASSERT_OK(req);
    ASSERT_TRUE(req->responses.back()->proto.profile.has_value());
    const auto& ops = req->responses.back()->proto.profile->ops;
    ASSERT_EQ(1u, ops.size());
    ASSERT_EQ(1u, ops[0].pieces.size());
    const auto& piece = ops[0].pieces[0];
    EXPECT_EQ("knn", piece.kind);
    EXPECT_EQ(c.exact ? "exact" : "ivf", piece.strategy);
    auto reference = profileNumber(piece, "reference_nlist");
    auto initial = profileNumber(piece, "initial_nprobe");
    auto nlist = profileNumber(piece, "segment_nlist");
    auto probed = profileNumber(piece, "lists_probed");
    EXPECT_FALSE(profileNumber(piece, "effective_nprobe"));
    EXPECT_FALSE(profileNumber(piece, "refine_target"));
    if (c.exact) {
      EXPECT_FALSE(reference); EXPECT_FALSE(initial); EXPECT_FALSE(nlist); EXPECT_FALSE(probed);
      continue;
    }
    ASSERT_TRUE(reference); ASSERT_TRUE(initial); ASSERT_TRUE(nlist); ASSERT_TRUE(probed);
    EXPECT_EQ(defaultIvfNList(160), *reference);
    EXPECT_NEAR(stats.initialBudget.load() * *reference, *initial, 1e-5);
    if (c.nprobe) {
      EXPECT_DOUBLE_EQ(std::max((double)c.nprobe, c.minScanFraction * *reference), *initial);
    }
    EXPECT_EQ(aux->getNList(), *nlist);
    EXPECT_GT(*probed, 0);
    EXPECT_LE(*probed, *nlist);
  }
}

TEST_F(KnnQueryTest, completionRetiresBoundedQuotaAndRefillsActiveSlot) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests, KnnQuery::tuning.plannerCosts, KnnQuery::tuning.selector);
  KnnQuery::tuning.completion = KnnQuery::Completion::AUTO;
  KnnQuery::tuning.selector = KnnPlanner::Selector::FOLD;
  KnnQuery::tuning.plannerCosts.units.fill(0);
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::EXACT_DIM] = 500;
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::ENTRY_BITMAP] = 16;
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(8, 2, 2), 4);
  for (int i = 0; i < 128; i++)
    h.index(flatdoc("id", "a" + std::to_string(i), "keep_s", i == 0 ? "yes" : "no", "emb_vs",
        std::vector<std::vector<float>>(40, {(float)i + 1, 0, 0, 0})));
  h.commit({"*"});
  for (int i = 0; i < 1024; i++)
    h.index(flatdoc("id", "b" + std::to_string(i), "keep_s", "yes", "emb_vs",
        std::vector<std::vector<float>>{{1000 + (float)i, 0, 0, 0}}));
  h.commit({"*"});
  std::vector<std::string> expected;
  for (bool exact : {true, false}) {
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, "emb_vs", {0, 0, 0, 0}, 7, 0, 0, exact);
    addMatchFilter(cur, "keep_s", "yes");
    req->execute(false);
    ASSERT_OK(req);
    if (exact) expected = resultIds(*req);
    else {
      EXPECT_EQ(expected, resultIds(*req));
      ASSERT_EQ(1u, stats.completions.size()) << "ivf=" << stats.plannedIvf << " entries=" << stats.work.physicalEntries
          << " bitmap=" << stats.work.selectorBitmap << " rounds=" << stats.rounds << " budget=" << stats.initialBudget
          << " target=" << stats.targetDocs << " reads=" << stats.terminalReads;
      EXPECT_EQ(0, stats.completions[0].segment);
      EXPECT_EQ(stats.completions[0].entries, stats.segmentWork[0].physicalEntries);
      EXPECT_GE(stats.segmentWork[1].seedReads, stats.targetDocs.load());
      EXPECT_EQ(0, stats.segmentWork[1].exactVectors);
    }
  }
}

TEST_F(KnnQueryTest, completionPreviewPreservesAllocationAndPins) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests, KnnQuery::tuning.plannerCosts);
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::EXACT_DIM] = 1e9; // Preview, but decline every automatic switch.
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(16, 4), 4);
  for (int seg = 0; seg < 2; seg++) {
    for (int i = 0; i < 512; i++)
      h.index(flatdoc("id", std::to_string(seg * 512 + i), "keep_s", i >= 460 ? "yes" : "no",
          "emb_v", std::vector<float>{(float)i + 1 + seg * 0.1f, 0, 0, 0}));
    h.commit({"*"});
  }
  h.deleteByIds({"10", "20", "500", "700"}, UpdateMessage::COMMIT);
  for (int nprobe : {0, 1}) {
    std::vector<std::string> expected;
    std::vector<RecordedVectorRound> baseline;
    int64_t allocatorEntries = 0;
    for (auto mode : {KnnQuery::Completion::OFF, nprobe ? KnnQuery::Completion::FORCE : KnnQuery::Completion::AUTO}) {
      KnnQuery::tuning.completion = mode;
      KnnQuery::Stats stats;
      KnnQuery::statsForTests = &stats;
      std::vector<RecordedVectorRound> rounds;
      EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
      auto req = localReq(h.getSearchEngine());
      auto& cur = req->collection("main").topDocs("q");
      configKnn(cur, "emb_v", {0, 0, 0, 0}, 3, nprobe);
      addMatchFilter(cur, "keep_s", "yes");
      req->execute(false);
      ASSERT_OK(req);
      EXPECT_EQ(0, stats.switches.load());
      if (mode == KnnQuery::Completion::OFF) {
        expected = resultIds(*req); baseline = rounds; allocatorEntries = stats.work.allocatorEntries;
        if (!nprobe) { EXPECT_GT(rounds.size(), 1u); }
      } else {
        EXPECT_EQ(expected, resultIds(*req));
        ASSERT_EQ(baseline.size(), rounds.size());
        EXPECT_EQ(allocatorEntries, stats.work.allocatorEntries);
        for (size_t r = 0; r < rounds.size(); r++) {
          EXPECT_EQ(baseline[r].kind, rounds[r].kind);
          EXPECT_EQ(baseline[r].target, rounds[r].target);
          EXPECT_EQ(baseline[r].result.work.listSetups, rounds[r].result.work.listSetups);
          EXPECT_EQ(baseline[r].result.work.physicalEntries, rounds[r].result.work.physicalEntries);
          EXPECT_EQ(baseline[r].result.work.selectorPasses, rounds[r].result.work.selectorPasses);
        }
      }
    }
  }
}

TEST_F(KnnQueryTest, completionIgnoresOverlayWithNoLiveVectors) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::tuning.completion, KnnQuery::statsForTests);
  KnnQuery::tuning.completion = KnnQuery::Completion::FORCE;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 1), 4);
  h.getIndexWriter()->setMergeFactor(100);
  std::vector<std::string> deleted;
  for (int i = 0; i < 256; i++) {
    auto doc = flatdoc("id", "a" + std::to_string(i));
    if (i % 2 == 0) {
      doc.emplace_back("emb_v", std::vector<float>{(float)i, 0, 0, 0});
      deleted.push_back("a" + std::to_string(i));
    }
    h.index(doc);
  }
  h.commit({"*"});
  for (int i = 0; i < 256; i++)
    h.index(flatdoc("id", "b" + std::to_string(i), "emb_v", std::vector<float>{(float)i + 1, 0, 0, 0}));
  h.commit({"*"});
  h.deleteByIds(deleted, UpdateMessage::COMMIT);
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  auto* req = makeKnnReq(*luxirNode, "emb_v", {0, 0, 0, 0}, 3);
  req->execute(false);
  EXPECT_EQ(resultIds(*req), (std::vector<std::string>{"b0", "b1", "b2"}));
  req->done();
  ASSERT_EQ(1u, stats.completions.size());
  EXPECT_EQ(1, stats.completions[0].segment);
  EXPECT_EQ(1, stats.slotsBuilt.load());
  EXPECT_EQ(0, stats.segmentWork[0].physicalEntries);
  EXPECT_EQ(0, stats.segmentWork[0].exactVectors);
}

TEST_F(KnnQueryTest, exactWorkPredictionMatchesExecution) {
  SearchOverridesGuard saved(KnnQuery::tuning, KnnQuery::statsForTests);
  for (int shape : {0, 1, 2, 3}) {
    CollectionHelper h("main");
    h.clear();
    bool multi = shape >= 2, sparse = shape % 2;
    std::string field = multi ? "emb_vs" : "emb_v";
    if (multi) installMultiVecSchema(h.collection(), api::VectorMetric::L2);
    else installVecSchema(h.collection(), api::VectorMetric::L2);
    for (int i = 0; i < 128; i++) {
      auto doc = flatdoc("id", std::to_string(i));
      if (!sparse || i % 4) {
        std::vector<float> v{(float)i, 0};
        if (multi) doc.emplace_back(field, std::vector<std::vector<float>>(1 + i % 5, v));
        else doc.emplace_back(field, v);
      }
      h.index(doc);
    }
    h.commit();
    for (bool deletes : {false, true}) {
      if (deletes) h.deleteByIds({"13", "100"}, UpdateMessage::COMMIT);
      auto reader = h.getIndexWriter()->snapshots.readers.getReader();
      auto& seg = reader->segments()[0];
      const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr(field);
      for (int domainKind : {0, 1, 2, 3}) for (double density : {-1.0, 0.6, (double)INFINITY}) {
        SCOPED_TRACE(::testing::Message() << shape << '/' << deletes << '/' << domainKind << '/' << density);
        KnnQuery::tuning.flatDomainDensityThreshold = density;
        std::vector<int32_t> members;
        RAMBitDocSet bitmap(128);
        for (int i = 0; i < 128; i++) if ((!deletes || (i != 13 && i != 100))
            && (domainKind == 3 ? i % 4 != 2 : i % 4 == 1)) {
          members.push_back(i); bitmap.mutableBits().set(i);
        }
        ArrDocSet array(std::move(members));
        DocSet* domain = domainKind == 0 ? seg.liveDocSet()
            : domainKind == 1 ? (DocSet*)&array : &bitmap;
        KnnQuery::Stats stats;
        KnnQuery::statsForTests = &stats;
        MemPool pool;
        Query::Context context(pool, *reader);
        std::vector<float> q{0, 0};
        KnnQuery query(field, type, q, 3, 0, 0, 0, true);
        auto* weight = query.createWeight(context, Query::NEED_SCORES);
        std::array<DocSet*, 1> domains{domain};
        Query::Weight::PrepareContext prepare(*reader, domains, nullptr, nullptr);
        auto prepared = weight->prepare(prepare);
        EXPECT_EQ(1, stats.plannedExact);
        for (size_t unit = 0; unit < KnnPlanner::NUM_UNITS; unit++) {
          if (multi && deletes && domainKind == 0
              && (unit == KnnPlanner::EXACT_DIM || unit == KnnPlanner::MULTI_MAP)) {
            EXPECT_GE(stats.predictedExactWork[unit], stats.costWork[unit]) << KnnPlanner::unitNames[unit];
          } else {
            EXPECT_EQ(stats.predictedExactWork[unit], stats.costWork[unit]) << KnnPlanner::unitNames[unit];
          }
        }
      }
    }
  }
}

TEST_F(KnnQueryTest, lowMultiplicityBitsetHasExactCoverageTarget) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::tuning.selector);
  KnnQuery::tuning.selector = KnnPlanner::Selector::AUTO;
  CollectionHelper h("main");
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(64, 2, 2), 4);
  for (int i = 0; i < 4096; i++)
    h.index(flatdoc("id", std::to_string(i), "emb_vs",
        std::vector<std::vector<float>>(i % 3 == 0 ? 1 : 8, {(float)i, 0, 0, 0})));
  h.commit({"*"});
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  auto& seg = reader->segments()[0];
  RAMBitDocSet domain(4096);
  for (int i = 0; i < 4096; i += 3) domain.mutableBits().set(i);
  const auto& columnInfo = *reader->field("emb_vs").at(0);
  VectorReader vr(seg.postingsReader(), columnInfo);
  auto counts = KnnQuery::countEligible(vr, &domain, nullptr, seg.maxDoc());
  ASSERT_GT(domain.card(), 1024);
  EXPECT_EQ(domain.card(), counts.eligibleDocs);
  EXPECT_TRUE(counts.vectorsEstimated);
  EXPECT_GT(counts.eligibleVectors, domain.card());
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  std::vector<RecordedVectorRound> rounds;
  EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
  MemPool pool;
  Query::Context context(pool, *reader);
  const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr("emb_vs");
  std::vector<float> q{0, 0, 0, 0};
  // The former average-multiplicity obligation at this floor was
  // unreachable, even after scanning every list.
  EXPECT_GT(0.25 * (domain.card() * vr.numVectors() / vr.docsWithField()), domain.card());
  KnnQuery query("emb_vs", type, q, 3, 0, 8, 0.25f);
  std::array<DocSet*, 1> domains{&domain};
  Query::Weight::PrepareContext prepare(*reader, domains, nullptr, nullptr);
  int64_t walks = KnnQuery::domainWalksForTests.load();
  for (int run = 1; run <= 2; run++) {
    rounds.clear();
    auto prepared = query.createWeight(context, Query::NEED_SCORES)->prepare(prepare);
    EXPECT_EQ(walks + run, KnnQuery::domainWalksForTests.load());
    EXPECT_DOUBLE_EQ(stats.initialBudget * domain.card(), stats.targetExamined);
    EXPECT_EQ(run * domain.card(), stats.foldedEligible);
    ASSERT_EQ(1u, rounds.size());
    EXPECT_FALSE(rounds.back().result.breadthExhausted);
    EXPECT_LT(stats.coveredFraction, run * 0.6);
  }
}

TEST_F(KnnQueryTest, examinedSamplingSlackAvoidsExtraBreadth) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::statsForTests);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(64, 2, 2), 4);
  for (int i = 0; i < 2048; i++) {
    bool keep = (i % 4 == 0 && i >= 64) || (i >= 1984 && i % 4 == 1);
    h.index(flatdoc("id", std::to_string(i), "keep_s", keep ? "yes" : "no",
        "emb_v", std::vector<float>{(float)i, 0, 0, 0}));
  }
  h.commit({"*"});
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  std::vector<RecordedVectorRound> rounds;
  EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
  auto req = localReq(h.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  configKnn(cur, "emb_v", {0, 0, 0, 0}, 3, 0, 8, false, 0.5);
  addMatchFilter(cur, "keep_s", "yes");
  req->execute(false);
  ASSERT_OK(req);
  ASSERT_EQ(1u, rounds.size());
  EXPECT_EQ(VectorSearchRound::BREADTH, rounds[0].kind);
  double target = stats.targetExamined;
  EXPECT_LT(stats.newListSelectorPasses, target);
  EXPECT_GE(stats.newListSelectorPasses, target - 2 * std::sqrt(target));
  EXPECT_FALSE(rounds[0].result.breadthExhausted);
}

// Completing segment 0 exactly leaves the scan fraction of segment 1 as it was:
// its share of the lists is not all scanned yet, and the next round scans the
// rest of it without repeating a list or folding the domain again.
TEST_F(KnnQueryTest, documentCompletionPreservesScannedPool) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning, KnnQuery::statsForTests);
  KnnQuery::tuning.completion = KnnQuery::Completion::AUTO;
  KnnQuery::tuning.selector = KnnPlanner::Selector::FOLD;
  KnnQuery::tuning.plannerCosts.units.fill(0);
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::EXACT_DIM] = 500;
  KnnQuery::tuning.plannerCosts.units[KnnPlanner::ENTRY_BITMAP] = 16;
  KnnQuery::tuning.filteredCoverageAlpha = 0.5; // The crafted sizes assume this exponent.
  CollectionHelper h("main");
  h.getIndexWriter()->setMergeFactor(100);
  installMultiVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(16, 2, 2), 4);
  for (int s = 0; s < 2; s++) {
    for (int i = 0; i < 1024; i++) {
      bool keep = s ? i > 0 : i == 1023; // Not every doc: segment 1 stays filtered.
      float value = !s && keep ? 10000 : (float)i * (s ? 1.5f : 1.0f);
      h.index(flatdoc("id", std::to_string(s * 1024 + i), "keep_s", keep ? "yes" : "no",
          "emb_vs", std::vector<std::vector<float>>(i == 1022 ? 2 : 1, {value, 0, 0, 0})));
    }
    h.commit({"*"});
  }
  std::vector<std::string> expected;
  for (bool exact : {true, false}) {
    KnnQuery::Stats stats;
    KnnQuery::statsForTests = &stats;
    std::vector<RecordedVectorRound> rounds;
    EngineWrapperGuard wrapper([&](VectorEngine& engine) { return std::make_unique<RecordingVectorEngine>(engine, rounds); });
    auto req = localReq(h.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    configKnn(cur, "emb_vs", {0, 0, 0, 0}, 3, 0, 8, exact);
    addMatchFilter(cur, "keep_s", "yes");
    req->execute(false);
    ASSERT_OK(req);
    if (exact) expected = resultIds(*req);
    else {
      EXPECT_EQ(expected, resultIds(*req));
      ASSERT_EQ(1u, stats.completions.size());
      EXPECT_EQ(0, stats.completions[0].segment);
      ASSERT_EQ(3u, rounds.size());
      EXPECT_EQ(VectorSearchRound::COMPLETION, rounds[1].kind);
      EXPECT_EQ(0, rounds[1].result.work.physicalEntries);
      EXPECT_EQ(VectorSearchRound::BREADTH, rounds[2].kind);
      EXPECT_GE(rounds[2].result.coveredFraction, rounds[0].target);
      EXPECT_EQ(2, stats.segmentWork[1].ivfRounds);
      EXPECT_LE(stats.segmentWork[1].physicalEntries, 1025); // No list twice.
      EXPECT_EQ(1, stats.segmentWork[1].foldDocs); // The one-doc complement.
      EXPECT_EQ(17, stats.segmentWork[1].foldWords); // One fold, no reopening.
    }
  }
}

TEST_F(KnnQueryTest, rankEligibilityUsesRequestMemory) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  SearchOverridesGuard saved(KnnQuery::tuning.selector);
  KnnQuery::tuning.selector = KnnPlanner::Selector::FOLD;
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 256; i++)
    h.index(flatdoc("id", std::to_string(i), "emb_v", std::vector<float>{(float)i, 0, 0, 0}));
  h.commit({"*"});
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  std::vector<int32_t> members;
  RAMBitDocSet bitmap(256);
  for (int i = 0; i < 256; i += 2) { members.push_back(i); bitmap.mutableBits().set(i); }
  ArrDocSet array(std::move(members));
  RequestMemTracker sizing(0);
  size_t initialBytes;
  {
    KnnIntervalCollector<false> collector(3, sizing, "emb_v");
    initialBytes = sizing.bytes();
  }
  for (bool borrowed : {false, true}) {
    // The owned rank map needs 32 bytes before scanning. A borrowed map
    // reaches interval allocation instead; neither leaves charges on failure.
    RequestMemTracker tracker(initialBytes + 31);
    MemPool pool;
    google::protobuf::Arena arena;
    Query::PlanningContext planning(pool, *reader, {}, nullptr, {}, nullptr, &tracker);
    auto* context = Query::Context::create(&arena, planning);
    const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr("emb_v");
    std::vector<float> q{0, 0, 0, 0};
    KnnQuery query("emb_v", type, q, 3, 0, 8, 1);
    std::array<DocSet*, 1> domains{borrowed ? (DocSet*)&bitmap : &array};
    Query::Weight::PrepareContext prepare(*reader, domains, nullptr, nullptr);
    try {
      query.createWeight(*context, Query::NEED_SCORES)->prepare(prepare);
      FAIL() << "expected request memory breaker";
    } catch (const std::exception& error) {
      EXPECT_NE(std::string::npos, std::string(error.what()).find(borrowed ? "knn interval state" : "knn rank eligibility")) << error.what();
    }
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_F(KnnQueryTest, candidateCapStillAdmitsLaterExactHits) {
  class ExactLastEngine final : public VectorEngine {
    VectorEngine& inner;
  public:
    explicit ExactLastEngine(VectorEngine& inner) : inner(inner) {}
    VectorSearchResult search(const VectorSearchRequest& request) override {
      auto result = inner.search(request);
      // Real IVF candidates followed by a flat witness. Duplicate a bounded
      // candidate to exercise an over-cap hit before the exact channel.
      std::stable_sort(result.hits.begin(), result.hits.end(), [](const auto& a, const auto& b) {
        return a.segOrd < b.segOrd;
      });
      result.hits.insert(result.hits.begin(), result.hits.front());
      for (auto& hit : result.hits) if (hit.segOrd == 1) hit.score += 1;
      return result;
    }
  };
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(16);
  MaxKnnCandidatesGuard cap(1);
  EngineWrapperGuard wrapper([](VectorEngine& engine) { return std::make_unique<ExactLastEngine>(engine); });
  CollectionHelper h("main");
  h.getIndexWriter()->setMergeFactor(100);
  installVecSchema(h.collection(), api::VectorMetric::L2, pqAnn(4, 2, 2), 4);
  for (int i = 0; i < 128; i++)
    h.index(flatdoc("id", std::to_string(i), "emb_v", std::vector<float>{(float)i, 0, 0, 0}));
  h.commit({"*"});
  h.index(flatdoc("id", "flat", "emb_v", std::vector<float>{10, 0, 0, 0}));
  h.commit();
  auto req = localReq(h.getSearchEngine());
  configKnn(req->collection("main").topDocs("q"), "emb_v", {0, 0, 0, 0}, 1, 0, 1, false, 1);
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ((std::vector<std::string>{"flat"}), resultIds(*req));
  ASSERT_EQ(1u, resultScores(*req).size());
  EXPECT_FLOAT_EQ(1 + 1.0f / 101, resultScores(*req)[0]);
}

TEST_F(KnnQueryTest, smallFieldsScanExactlyAndSmallSegmentsProbeMinimumLists) {
  IvfTestGuard ivf;
  SearchOverridesGuard saved(KnnQuery::statsForTests, KnnQuery::tuning.routing,
                             KnnQuery::tuning.segmentMinListMaxVectors);
  CollectionHelper h("main");
  installVecSchema(h.collection(), api::VectorMetric::L2, rabitqAnn(), 4);
  std::mt19937 rng(5);
  std::normal_distribution<float> gauss;
  for (int n : {2000, 200}) {
    for (int i = 0; i < n; i++) h.index(flatdoc("id", std::to_string(n) + "_" + std::to_string(i),
        "embedding_v", std::vector<float>{gauss(rng), gauss(rng), gauss(rng), gauss(rng)}));
    h.commit({"*"});
  }
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(reader->segments().size(), 2u);
  ASSERT_EQ(reader->segments()[1].maxDoc(), 200);
  auto run = [&]() {
    auto stats = std::make_unique<KnnQuery::Stats>();
    KnnQuery::statsForTests = stats.get();
    auto req = localReq(h.getSearchEngine());
    configKnn(req->collection("main").topDocs("q"), "embedding_v", {0, 0, 0, 0}, 5, 0, 0);
    req->execute();
    EXPECT_OK(req);
    KnnQuery::statsForTests = nullptr;
    return stats;
  };

  // Both segments have overlays, but the field is under exactBelowVectors.
  KnnQuery::tuning.routing = KnnQuery::Routing::AUTO;
  KnnQuery::tuning.exactBelowVectors = 8192;
  auto small = run();
  EXPECT_EQ(small->plannedExact.load(), 2);
  EXPECT_EQ(small->plannedIvf.load(), 0);

  // On IVF the small segment probes ceil(2 * sqrt(14)) = 8 of its 14 lists
  // (dimFactor 1 at 4 dims); the shared budget alone gives it fewer.
  KnnQuery::tuning.routing = KnnQuery::Routing::FORCE_IVF;
  KnnQuery::tuning.segmentMinListMaxVectors = 1000;
  KnnQuery::tuning.segmentMinListScale = 2;
  EXPECT_EQ(run()->segmentWork[1].listSetups, 8);
  KnnQuery::tuning.segmentMinListScale = 0;
  EXPECT_LT(run()->segmentWork[1].listSetups, 8);
}

// The lazy coarse ranking must reproduce FAISS's full k = nlist quantizer
// search exactly (distances and order, ties included), however far it has
// been advanced.  Duplicate centroids force exact distance ties on both
// FAISS result paths (heap below 100 lists, reservoir above).
TEST(KnnCoarseRanking, lazyRankingMatchesFullQuantizerSearch) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  for (int d : {8, 128, 768}) for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
    for (int nlist : {1, 50, 300}) {
      faiss::IndexFlat quantizer(d, metric);
      std::vector<float> centroids;
      for (int j = 0; j < nlist; j++) {
        if (j % 3 == 2) {
          std::vector<float> prev(centroids.end() - d, centroids.end());
          centroids.insert(centroids.end(), prev.begin(), prev.end());
        } else {
          for (int c = 0; c < d; c++) centroids.push_back(uni(rng));
        }
      }
      quantizer.add(nlist, centroids.data());
      faiss::IndexIVFFlat ivf(&quantizer, d, (size_t)nlist, metric);
      for (int q = 0; q < 5; q++) {
        std::vector<float> query(d);
        for (auto& x : query) x = uni(rng);
        std::vector<faiss::idx_t> ids((size_t)nlist);
        std::vector<float> dists((size_t)nlist);
        quantizer.search(1, query.data(), nlist, dists.data(), ids.data());
        auto ranking = KnnQuery::rankCentroids(ivf, query.data());
        ASSERT_EQ(ranking.ranked, 0u) << "a flat quantizer ranks lazily";
        ASSERT_EQ(ranking.entries.size(), (size_t)nlist);
        for (size_t i = 0; i < (size_t)nlist; i++) {
          ASSERT_TRUE(ranking.valid(i));
          ASSERT_EQ(ranking.entries[i].listId, ids[i])
              << "d " << d << " metric " << (int)metric << " nlist " << nlist << " rank " << i;
          ASSERT_EQ(std::bit_cast<uint32_t>(ranking.entries[i].dist),
                    std::bit_cast<uint32_t>(dists[i]));
        }
        EXPECT_FALSE(ranking.valid((size_t)nlist));
      }
    }
  }
}
