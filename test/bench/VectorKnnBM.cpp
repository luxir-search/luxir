// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/reader/VectorAuxReader.h"
#include "luxir/reader/VectorReader.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"
#include "test/KnnTestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace api = luxir::api;

namespace {

// Benchmark codec selector (the "codec" benchmark arg): the field's schema
// ann settings, so the production path is what gets measured.
enum BenchCodec : int32_t {
  RABITQ1 = 0,  // explicit RaBitQ: 1-bit codes, 4-bit queries
  PQ = 1,       // IVF+PQ with its defaults (M <= 32, 8 bits)
  RABITQ4 = 2,  // extended RaBitQ, 4 bits per dimension
  RABITQ2 = 3,
  PQ_D8 = 4,    // IVF+PQ, dims/8 sub-quantizers: one code byte per 8 dims,
                // about the bytes of 1-bit RaBitQ
};

const char* benchCodecName(int32_t codec) {
  switch (codec) {
    case RABITQ1: return "rabitq1";
    case PQ: return "pq";
    case RABITQ4: return "rabitq4";
    case RABITQ2: return "rabitq2";
    case PQ_D8: return "pq_d8";
    default: return "?";
  }
}

int32_t benchRaBitQBits(int32_t codec) {
  return codec == RABITQ4 ? 4 : codec == RABITQ2 ? 2 : 1;
}

void setBenchAnn(api::FieldDef& f, int32_t dims, int32_t codec) {
  if (codec == PQ || codec == PQ_D8) {
    f.ann = pqAnn(luxir::unit_tests ? 4 : 0,
                  luxir::unit_tests ? 2 : codec == PQ_D8 ? dims / 8 : 0,
                  luxir::unit_tests ? 1 : 8);
  } else {
    // LUXIR_VECTOR_NLIST overrides the default list count, to weigh per-list
    // against per-code work at equal coverage (nprobe is a scan fraction).
    const char* nlist = std::getenv("LUXIR_VECTOR_NLIST");
    f.ann = rabitqAnn(luxir::unit_tests ? 4 : nlist ? std::atoi(nlist) : 0, benchRaBitQBits(codec));
  }
}

void installVectorBenchSchema(Collection& col, int32_t dims,
                              api::VectorMetric metric = api::VectorMetric::IP,
                              int32_t codec = RABITQ1) {
  SchemaBuilder b;

  auto& single = b.templ("_v");
  single.type = api::FieldDef_::FieldClass::VECTOR;
  single.column = true;
  single.dims = dims;
  single.metric = metric;
  setBenchAnn(single, dims, codec);

  auto& multi = b.templ("_vs");
  multi.type = api::FieldDef_::FieldClass::VECTOR;
  multi.column = true;
  multi.multi = api::FieldDef::MultiMode::DEFAULT;
  multi.dims = dims;
  multi.metric = metric;
  setBenchAnn(multi, dims, codec);

  b.set(col);
}

// The overlay engine/bits a codec arg produces, for index-reuse checks.
bool overlayMatchesCodec(const VectorAuxReader& vaux, int32_t codec) {
  if (codec == PQ || codec == PQ_D8) {
    return vaux.getEngine() == VectorAuxMeta::ENGINE_IVFPQ
      && (codec == PQ_D8) == (vaux.getPqM() == vaux.getDims() / 8);
  }
  return vaux.isRaBitQ() && vaux.getRaBitQBits() == benchRaBitQBits(codec);
}

float nextFloat(SplitMix64& rng) {
  return ((float)((int32_t)rng.rint((int64_t)2001) - 1000)) / 1000.0f;
}

// Forces eligibility so the benchmark measures the aux path. Real runs keep
// the production training floors; unit-test mode shrinks them for tiny corpora.
struct IvfBenchGuard {
  SearchOverridesGuard<int64_t, int64_t, int64_t, int64_t> saved{
    VectorIndexBuilder::ivfPqMinTrainingVectors, VectorIndexBuilder::ivfRaBitQMinTrainingVectors,
    VectorIndexBuilder::ivfBuildThresholdScanCost, VectorIndexBuilder::ivfBuildMinRowsPerTask};

  IvfBenchGuard() {
    VectorIndexBuilder::ivfBuildThresholdScanCost = 0;
    if (luxir::unit_tests) {
      VectorIndexBuilder::ivfPqMinTrainingVectors = 16;
      VectorIndexBuilder::ivfRaBitQMinTrainingVectors = 16;
    }
    // LUXIR_BENCH_IVF_MIN_ROWS overrides the row floor of the build's TBB
    // partitions: a value above any corpus runs row work on the calling
    // thread for A/B comparison. PQ codebooks still train per sub-quantizer.
    if (const char* rows = std::getenv("LUXIR_BENCH_IVF_MIN_ROWS")) {
      VectorIndexBuilder::ivfBuildMinRowsPerTask = std::atoll(rows);
    }
  }
};

std::vector<float> makeVector(int64_t docId, int32_t dims, int32_t valueOrd) {
  SplitMix64 rng((uint64_t)docId * 0x9e3779b97f4a7c15ULL + (uint64_t)(valueOrd + 1) * 0xbf58476d1ce4e5b9ULL);
  std::vector<float> vec((size_t)dims);
  for (int32_t i = 0; i < dims; i++) {
    vec[(size_t)i] = nextFloat(rng);
  }
  return vec;
}

std::vector<float> makeQueryVector(int32_t dims) {
  SplitMix64 rng(0x123456789abcdef0ULL);
  std::vector<float> vec((size_t)dims);
  for (int32_t i = 0; i < dims; i++) {
    vec[(size_t)i] = nextFloat(rng);
  }
  return vec;
}

// The deepen-forcing corpus shape (skew=true): one doc in a thousand is a
// "hog" holding 32 vectors clustered tightly right next to the fixed bench
// query; the rest hold 2 independent random vectors.  Every vector the
// engine ranks near the query then belongs to one of ~50 hog docs, so the
// round-1 pool collapses to far fewer docs than targetDocReq and the widen
// loop must take depth rounds.  (The realistic analog: long chunked
// documents that match the query own all the best chunks.)  The shape is
// deliberately extreme because two softer skews DON'T deepen, which is
// worth remembering: uniform corpora never underfill (avgMult is exact for
// them), and "many mildly-near hogs" doesn't either under IVF+PQ -
// quantization error smears the per-doc clusters across the approximate
// ranking, spreading the top pool over plenty of distinct docs.  Underfill
// requires the near-query vector population itself to be owned by few docs.
// The flat column engine never deepens on multiplicity at all (it
// doc-collapses during its scan), so the skew point is IVF-only.
bool skewHog(int64_t docId) { return docId % 1000 == 0; }

Doc makeVectorDoc(int64_t docId, int32_t dims, int32_t valuesPerDoc, bool skew) {
  std::string id = "d" + std::to_string(docId);
  if (valuesPerDoc == 1 && !skew) {
    return flatdoc("id", id, "bench_v", makeVector(docId, dims, 0));
  }

  std::vector<std::vector<float>> values;
  if (skew && skewHog(docId)) {
    std::vector<float> query = makeQueryVector(dims);
    std::vector<float> center = makeVector(docId, dims, 0);
    for (int32_t i = 0; i < dims; i++) {
      center[(size_t)i] = query[(size_t)i] + 0.02f * center[(size_t)i];
    }
    constexpr int32_t hogValues = 32;
    values.reserve((size_t)hogValues);
    for (int32_t v = 0; v < hogValues; v++) {
      std::vector<float> jitter = makeVector(docId, dims, v + 1);
      for (int32_t i = 0; i < dims; i++) {
        jitter[(size_t)i] = center[(size_t)i] + 0.01f * jitter[(size_t)i];
      }
      values.push_back(std::move(jitter));
    }
  } else {
    int32_t numValues = skew ? 2 : valuesPerDoc;
    values.reserve((size_t)numValues);
    for (int32_t i = 0; i < numValues; i++) {
      values.push_back(makeVector(docId, dims, i));
    }
  }
  return flatdoc("id", id, "bench_vs", values);
}

void indexVectorBatch(CollectionHelper& helper, int64_t startDoc, int64_t count,
                      int32_t dims, int32_t valuesPerDoc, bool skew) {
  constexpr int64_t batchSize = 256;
  std::vector<Doc> docs;
  docs.reserve((size_t)batchSize);

  for (int64_t i = 0; i < count; i++) {
    docs.push_back(makeVectorDoc(startDoc + i, dims, valuesPerDoc, skew));
    if ((int64_t)docs.size() == batchSize) {
      helper.indexAll(docs);
      docs.clear();
    }
  }
  if (!docs.empty()) {
    helper.indexAll(docs);
  }
}

void buildVectorBenchIndex(CollectionHelper& helper, int64_t nDocs, int32_t dims,
                           int32_t valuesPerDoc, bool buildFaissAux, bool skew = false) {
  helper.clear();
  installVectorBenchSchema(helper.collection(), dims);

  int64_t nSegs = luxir::unit_tests ? 2 : 4;
  int64_t baseSegDocs = nDocs / nSegs;
  int64_t remainder = nDocs % nSegs;
  int64_t docId = 0;
  for (int64_t seg = 0; seg < nSegs; seg++) {
    int64_t segDocs = baseSegDocs + (seg < remainder ? 1 : 0);
    indexVectorBatch(helper, docId, segDocs, dims, valuesPerDoc, skew);
    helper.commit();
    docId += segDocs;
  }

  if (buildFaissAux) {
    IvfBenchGuard guard;
    helper.commit({std::string("vec.")
                   + (valuesPerDoc == 1 && !skew ? "bench_v" : "bench_vs")});
  }
}

LocalReq* makeKnnBenchReq(SearchEngine& engine, std::string_view field,
                          const std::vector<float>& queryVec, int32_t k,
                          int32_t nprobe = 0, int32_t refineCandidates = 0,
                          bool exact = false, bool groups = false, bool scores = false) {
  auto* req = LocalReq::create(engine);
  req->collection("main").requestId("vector-bench");

  auto& cur = req->topDocs();
  cur.limit(k).countLimit().fields({"id"});
  if (scores) cur.getScores();
  cur.rawQuery() = qb::knn(cur.mr(), field, queryVec, k, nprobe, exact, refineCandidates);
  if (groups) {
    std::get<api::KnnQuery>(cur.rawQuery().kind).unit = "groups";
    auto* collapse = new (cur.mr().allocate(sizeof(api::Collapse), alignof(api::Collapse))) api::Collapse();
    api::build::allocArray(collapse->field, 1, cur.mr())[0] = "id";
    std::get<api::TopDocs>(cur.rawOp().kind).collapse = collapse;
  }

  return req;
}

bool fingerprint(LocalReq& req, uint64_t& fp, std::string& error) {
  if (req.responses.empty()) {
    error = "missing search response";
    return false;
  }
  const auto& response = req.responses[0]->proto;
  if (response.error) {
    error = std::string(response.error->message);
    return false;
  }
  const auto* opPtr = response.ops.find("q");
  if (!opPtr || !std::holds_alternative<api::DocList>((*opPtr)->kind)) {
    error = "missing q doc list";
    return false;
  }
  const auto& docs = std::get<api::DocList>((*opPtr)->kind);
  fp = (uint64_t)(docs.found ? *docs.found : 0);
  const auto* idCol = docs.columns.find("id");
  if (!idCol || !std::holds_alternative<api::ColStr>(idCol->kind)) {
    error = "missing id column";
    return false;
  }
  const auto& ids = std::get<api::ColStr>(idCol->kind);
  for (const auto& id : ids.v) {
    fp = fp * 131 + (uint32_t)java_string_hashcode(id);
  }
  return true;
}

void BM_VectorKnn(benchmark::State& state, bool multiValued, bool faissAux,
                  bool skew = false) {
  luxir::test::TestReadScope reads;
  ForceIvfGuard forceIvf;
  int64_t nDocs = luxir::unit_tests
      ? LuxirTest::scaleTestWork(240)
      : state.range(0);
  int32_t dims = luxir::unit_tests ? 16 : 64;
  int32_t valuesPerDoc = multiValued ? 4 : 1;
  int32_t k = 10;

  CollectionHelper helper("main");
  buildVectorBenchIndex(helper, nDocs, dims, valuesPerDoc, faissAux, skew);
  std::vector<float> query = makeQueryVector(dims);
  std::string field = multiValued ? "bench_vs" : "bench_v";

  uint64_t expectedFp = 0;
  bool haveExpectedFp = false;
  int64_t folds0 = KnnQuery::seenFoldsForTests.load(std::memory_order_relaxed);
  RSSWatcher watcher;
  for (auto _ : state) {
    auto* req = makeKnnBenchReq(helper.getSearchEngine(), field, query, k);
    req->execute(false);
    std::string error;
    uint64_t fp = 0;
    bool ok = fingerprint(*req, fp, error);
    req->done();

    if (!ok) {
      state.SkipWithError(error.c_str());
      break;
    }
    if (haveExpectedFp && fp != expectedFp) {
      state.SkipWithError("KNN benchmark fingerprint changed");
      break;
    }
    expectedFp = fp;
    haveExpectedFp = true;
    benchmark::DoNotOptimize(fp);
  }

  auto mem = watcher.getDeltaKB();
  state.counters["fp"] = (double)expectedFp;
  state.counters["nDocs"] = (double)nDocs;
  state.counters["dims"] = (double)dims;
  state.counters["values"] = (double)valuesPerDoc;
  state.counters["aux"] = faissAux ? 1.0 : 0.0;
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
  state.counters["RSS_delta"] = mem.first / 1024;
  state.counters["RSS_max"] = mem.second / 1024;
  // ~1.0 when every query deepened (the skew points exist to pin this at 1;
  // the uniform points pin it at 0 - their collapse never underfills).
  state.counters["folds"] =
    (double)(KnnQuery::seenFoldsForTests.load(std::memory_order_relaxed) - folds0)
    / (double)state.iterations();
}

// Isolate flat traversal and preparation with an already-materialized domain.
// shape: dense single, sparse single (one doc in four), multi (four values).
// arm: 0 = sequential ranks, 1 = domain members. Corpus reuse keeps the
// small unit-test sweep cheap and avoids rebuilding between paired arms.
void BM_VectorKnnFlatDomain(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  int shape = (int)state.range(0), basisPoints = (int)state.range(1), arm = (int)state.range(2);
  int nDocs = luxir::unit_tests ? 240 : 200'000;
  int dims = luxir::unit_tests ? 8 : 128;
  CollectionHelper helper("flat_domain_" + std::to_string(shape));
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  if (reader->segments().empty()) {
    installVectorBenchSchema(helper.collection(), dims);
    std::vector<Doc> docs;
    for (int i = 0; i < nDocs; i++) {
      auto doc = shape == 1 && i % 4 != 0 ? flatdoc("id", std::to_string(i))
          : makeVectorDoc(i, dims, shape == 2 ? 4 : 1, false);
      docs.push_back(std::move(doc));
      if (docs.size() == 256 || i + 1 == nDocs) { helper.indexAll(docs); docs.clear(); }
    }
    helper.commit();
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
  }
  if (reader->segments().size() != 1) { state.SkipWithError("expected one flat segment"); return; }
  std::string field = shape == 2 ? "bench_vs" : "bench_v";
  auto& seg = reader->segments()[0];
  if (seg.getAuxReader("vec." + field)) { state.SkipWithError("unexpected vector overlay"); return; }
  int withValue = shape == 1 ? nDocs / 4 : nDocs;
  int count = std::max(1, withValue * basisPoints / 10000);
  std::vector<int32_t> members;
  for (int i = 0; i < count; i++) members.push_back((int)((int64_t)i * withValue / count) * (shape == 1 ? 4 : 1));
  ArrDocSet array(std::move(members));
  RAMBitDocSet bitmap(nDocs);
  array.forEach([&](int doc) { bitmap.mutableBits().set(doc); });
  // Match the normal array/bitset storage crossover, including a present
  // full domain so the 100% point still compares both filtered arms.
  DocSet* domain = count * (int)sizeof(int32_t) < nDocs / 8 ? (DocSet*)&array : &bitmap;
  const auto& type = (const VectorFieldType&)*reader->schema()->getFieldTypePtr(field);
  auto vector = makeQueryVector(dims);
  SearchOverridesGuard saved(KnnQuery::tuning.flatDomainDensityThreshold, KnnQuery::statsForTests);
  auto run = [&]() {
    MemPool pool;
    Query::Context context(pool, *reader);
    KnnQuery query(field, type, vector, 10);
    auto* weight = query.createWeight(context, Query::NEED_SCORES);
    std::array<DocSet*, 1> domains{domain};
    Query::Weight::PrepareContext prepare(*reader, domains, nullptr, nullptr);
    auto prepared = weight->prepare(prepare);
    auto* scorer = prepared->createScorer(pool, seg);
    uint64_t fp = 0;
    if (scorer) for (int doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next())
      fp = fp * 131 + (uint64_t)doc;
    return fp;
  };
  KnnQuery::tuning.flatDomainDensityThreshold = -1;
  uint64_t expected = run();
  KnnQuery::tuning.flatDomainDensityThreshold = INFINITY;
  if (run() != expected) { state.SkipWithError("flat traversal arms disagree"); return; }
  KnnQuery::tuning.flatDomainDensityThreshold = arm ? INFINITY : -1;
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  run();
  KnnQuery::statsForTests = nullptr;
  for (auto _ : state) {
    uint64_t fp = run();
    benchmark::DoNotOptimize(fp);
    if (fp != expected) { state.SkipWithError("flat traversal fingerprint changed"); break; }
  }
  state.counters["domain_density"] = (double)count / withValue;
  state.counters["domain_docs"] = (double)stats.domainDocsVisited.load();
  state.counters["domain_probes"] = (double)stats.domainProbes.load();
  state.counters["vectors_scored"] = (double)stats.vectorsScored.load();
  state.counters["nDocs"] = nDocs;
  state.counters["dims"] = dims;
}

// Exact kNN over one flat segment. mode is the max_parallel sent: 1 serial,
// 0 adaptive, -1 every unit; mode 2 is -1 with the segment left as one scan
// unit. The fingerprint pins identical results across the modes.
void BM_VectorKnnExactFlat(benchmark::State& state) {
  int64_t nDocs = luxir::unit_tests ? LuxirTest::scaleTestWork(1024) : state.range(0);
  int32_t dims = luxir::unit_tests ? 16 : (int32_t)state.range(1);
  int mode = (int)state.range(2);
  CollectionHelper helper("main");
  static std::pair<int64_t, int32_t> built{0, 0};
  if (std::exchange(built, std::pair{nDocs, dims}) != std::pair{nDocs, dims}) {
    helper.clear();
    installVectorBenchSchema(helper.collection(), dims);
    indexVectorBatch(helper, 0, nDocs, dims, 1, false);
    helper.commit();
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  if (reader->segments().size() != 1) { state.SkipWithError("expected one flat segment"); return; }
  SearchOverridesGuard saved(KnnQuery::scanTaskGrainVectors, KnnQuery::flatScanTaskGrainValues);
  if (luxir::unit_tests) {
    KnnQuery::scanTaskGrainVectors = 64;
    KnnQuery::flatScanTaskGrainValues = 64;
  }
  auto query = makeQueryVector(dims);
  auto run = [&](int32_t maxParallel) {
    auto* req = makeKnnBenchReq(helper.getSearchEngine(), "bench_v", query, 10, 0, 0, /*exact=*/true);
    req->execute(maxParallel);
    std::string error;
    uint64_t fp = 0;
    bool ok = fingerprint(*req, fp, error);
    req->done();
    if (!ok) throw std::runtime_error(error);
    return fp;
  };
  uint64_t expected = run(1);
  if (run(0) != expected || run(-1) != expected) {
    state.SkipWithError("exact flat fingerprint differs across modes");
    return;
  }
  if (mode == 2) KnnQuery::flatScanTaskGrainValues = KnnQuery::scanTaskGrainVectors = std::numeric_limits<int64_t>::max() / 4;
  int32_t maxParallel = mode == 2 ? -1 : mode;
  for (auto _ : state) benchmark::DoNotOptimize(run(maxParallel));
  state.counters["nDocs"] = (double)nDocs;
  state.counters["dims"] = dims;
  state.counters["mode"] = mode;
  state.counters["rate"] = benchmark::Counter((double)state.iterations(), benchmark::Counter::kIsRate);
}

// ---------------------------------------------------------------------------
// IVF+PQ recall benchmark.
//
// Measures recall@k of the production IVF+PQ defaults against ground truth
// from the exact contract path (KnnQuery.exact), through the same request
// pipeline - same filters, collapse, and score scale, so the only variable is
// the index. The nprobe arg sweeps breadth (0 = the query's adaptive default,
// large = exhaustive over lists); recall and latency move together, which is
// the curve that decides the shipping default.
//
// Data is clustered, not uniform: real embedding corpora cluster, and uniform
// random vectors are IVF's pathological worst case - recall measured on noise
// would slander any default.

// Cluster center for clusterId: deterministic, components in [-1, 1].
std::vector<float> clusterCenter(int32_t clusterId, int32_t dims) {
  SplitMix64 rng((uint64_t)(clusterId + 1) * 0x2545f4914f6cdd1dULL);
  std::vector<float> center((size_t)dims);
  for (int32_t i = 0; i < dims; i++) {
    center[(size_t)i] = nextFloat(rng);
  }
  return center;
}

// Doc vector: its cluster's center plus +-0.15 noise.  Deterministic per doc.
std::vector<float> makeClusteredVector(int64_t docId, int32_t dims, int32_t nClusters) {
  int32_t cluster = (int32_t)(docId % nClusters);
  std::vector<float> vec = clusterCenter(cluster, dims);
  SplitMix64 rng((uint64_t)docId * 0x9e3779b97f4a7c15ULL + 0x6a09e667f3bcc909ULL);
  for (int32_t i = 0; i < dims; i++) {
    vec[(size_t)i] += 0.15f * nextFloat(rng);
  }
  return vec;
}

// In-distribution query: a cluster center plus noise, distinct seed stream
// from any doc.
std::vector<float> makeClusteredQuery(int32_t queryOrd, int32_t dims, int32_t nClusters) {
  std::vector<float> vec = clusterCenter(queryOrd % nClusters, dims);
  SplitMix64 rng((uint64_t)(queryOrd + 1) * 0xd6e8feb86659fd93ULL);
  for (int32_t i = 0; i < dims; i++) {
    vec[(size_t)i] += 0.15f * nextFloat(rng);
  }
  return vec;
}

std::vector<int32_t> clusteredDocsPerSeg(int64_t nDocs, int64_t nSegs = 4) {
  if (luxir::unit_tests) nSegs = 2;
  std::vector<int32_t> docsPerSeg((size_t)nSegs);
  for (int64_t seg = 0; seg < nSegs; seg++) {
    docsPerSeg[(size_t)seg] = (int32_t)(nDocs / nSegs + (seg < nDocs % nSegs ? 1 : 0));
  }
  return docsPerSeg;
}

// Reuse check (same pattern as QueryBM / FacetBM): segment shape must match,
// but shape alone is ambiguous here - BM_VectorKnn builds same-sized indexes
// with uniform IP data - so also verify the aux is our clustered L2 build of
// the requested codec via its metadata.
bool clusteredIndexReusable(CollectionHelper& helper, std::span<const int32_t> docsPerSeg,
                            int32_t codec) {
  if (!helper.indexMatchesShape(docsPerSeg)) return false;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (const auto& seg : reader->segments()) {
    auto aux = seg.getAuxReader("vec.bench_v");
    if (!aux) return false;
    auto* vaux = dynamic_cast<VectorAuxReader*>(aux.get());
    if (vaux == nullptr || !overlayMatchesCodec(*vaux, codec) ||
        vaux->getMetric() != (int32_t)api::VectorMetric::L2) {
      return false;
    }
  }
  return true;
}

void buildClusteredVectorIndex(CollectionHelper& helper, int32_t dims, int32_t nClusters,
                               std::span<const int32_t> docsPerSeg, int32_t codec) {
  helper.clear();
  installVectorBenchSchema(helper.collection(), dims, api::VectorMetric::L2, codec);

  constexpr int64_t batchSize = 256;
  std::vector<Doc> docs;
  docs.reserve((size_t)batchSize);
  int64_t docId = 0;
  for (int32_t segDocs : docsPerSeg) {
    for (int32_t i = 0; i < segDocs; i++, docId++) {
      docs.push_back(flatdoc("id", "d" + std::to_string(docId),
                             "bench_v", makeClusteredVector(docId, dims, nClusters)));
      if ((int64_t)docs.size() == batchSize) {
        helper.indexAll(docs);
        docs.clear();
      }
    }
    if (!docs.empty()) {
      helper.indexAll(docs);
      docs.clear();
    }
    helper.commit();
  }
  helper.commit({"vec.bench_v"});
}

bool responseIds(LocalReq& req, std::vector<std::string>& out, std::string& error) {
  if (req.responses.empty()) {
    error = "missing search response";
    return false;
  }
  const auto& response = req.responses[0]->proto;
  if (response.error) {
    error = std::string(response.error->message);
    return false;
  }
  const auto* opPtr = response.ops.find("q");
  if (!opPtr) {
    error = "missing q response op";
    return false;
  }
  if (!std::holds_alternative<api::DocList>((*opPtr)->kind)) {
    error = "q response op is not a doc list";
    return false;
  }
  const auto& docs = std::get<api::DocList>((*opPtr)->kind);
  const auto* idCol = docs.columns.find("id");
  if (!idCol) {
    error = "missing id column";
    return false;
  }
  if (!std::holds_alternative<api::ColStr>(idCol->kind)) {
    error = "id column is not string";
    return false;
  }
  const auto& ids = std::get<api::ColStr>(idCol->kind);
  out.assign(ids.v.begin(), ids.v.end());
  return true;
}

void forceIvfBenchmark(benchmark::Benchmark* bench) {
  static std::optional<ForceIvfGuard> routing;
  bench->Setup([](const benchmark::State&) { routing.emplace(); });
  bench->Teardown([](const benchmark::State&) { routing.reset(); });
}

void BM_VectorKnnRecallBody(benchmark::State& state, bool parallelExec,
                            bool exact = false, bool groups = false) {
  luxir::test::TestReadScope reads;
  if (luxir::unit_tests && state.threads() > 4) {
    state.SkipWithMessage("reduced vector unit-test thread sweep");
    return;
  }
  int64_t nDocs = luxir::unit_tests
      ? LuxirTest::scaleTestDimension(240, 2)
      : 50'000;
  int32_t dims = luxir::unit_tests ? 16 : 64;
  int32_t nClusters = luxir::unit_tests ? 8 : 100;
  int32_t nQueries = luxir::unit_tests
      ? (int32_t)LuxirTest::scaleTestDimension(4, 2)
      : 16;
  int32_t nprobe = (int32_t)state.range(0);
  int32_t cand = (int32_t)state.range(1);  // candidate pool size; 0 = adaptive default
  int32_t k = (int32_t)state.range(2);
  int32_t codec = (int32_t)state.range(3);

  CollectionHelper helper("main");
  std::vector<int32_t> docsPerSeg = clusteredDocsPerSeg(nDocs);

  // Setup must be concurrency-safe: with ->Threads(N), every thread runs this
  // function body.  One thread builds (or confirms reuse of) the index and
  // the per-k ground truth under a mutex; the rest wait, then read.  Ground
  // truth is cached across benchmark instances per k - the index content is
  // fixed for the process lifetime.
  static std::mutex setupMutex;
  static std::map<int32_t, std::vector<std::vector<std::string>>> truthByK;
  bool reuseIndex;
  std::vector<std::vector<float>> queries;
  for (int32_t q = 0; q < nQueries; q++) {
    queries.push_back(makeClusteredQuery(q, dims, nClusters));
  }
  std::vector<std::vector<std::string>> truth;
  {
    std::lock_guard<std::mutex> lock(setupMutex);
    reuseIndex = clusteredIndexReusable(helper, docsPerSeg, codec);
    if (!reuseIndex) {
      IvfBenchGuard guard;
      buildClusteredVectorIndex(helper, dims, nClusters, docsPerSeg, codec);
    }
    auto it = truthByK.find(k);
    if (it == truthByK.end()) {
      std::vector<std::vector<std::string>> kTruth;
      for (int32_t q = 0; q < nQueries; q++) {
        auto* req = makeKnnBenchReq(helper.getSearchEngine(), "bench_v", queries[(size_t)q],
                                    k, /*nprobe=*/0, /*refineCandidates=*/0, /*exact=*/true);
        req->execute(false);
        std::vector<std::string> ids;
        std::string error;
        bool ok = responseIds(*req, ids, error);
        req->done();
        if (!ok) {
          state.SkipWithError(error.c_str());
          return;
        }
        kTruth.push_back(std::move(ids));
      }
      it = truthByK.emplace(k, std::move(kTruth)).first;
    }
    truth = it->second;
  }

  // Recall is measured deterministically OUTSIDE the timed loop: exactly one
  // ANN run per query, mean over all queries.  Averaging inside the loop
  // overweights early-rotation queries whenever the iteration count is not a
  // multiple of nQueries (~+-0.01 wobble observed).
  KnnQuery::Stats stats;
  std::optional<SearchOverridesGuard<KnnQuery::Stats*>> statsGuard;
  if (state.threads() == 1) {
    statsGuard.emplace(KnnQuery::statsForTests);
    KnnQuery::statsForTests = &stats;
  }
  double recallSum = 0;
  for (int32_t q = 0; q < nQueries; q++) {
    auto* req = makeKnnBenchReq(helper.getSearchEngine(), "bench_v",
                                queries[(size_t)q], k, nprobe, cand, exact, groups);
    req->execute(false);
    std::vector<std::string> ids;
    std::string error;
    bool ok = responseIds(*req, ids, error);
    req->done();
    if (!ok) {
      state.SkipWithError(error.c_str());
      return;
    }
    const auto& expected = truth[(size_t)q];
    int32_t hits = 0;
    for (const auto& id : ids) {
      if (std::find(expected.begin(), expected.end(), id) != expected.end()) hits++;
    }
    recallSum += (double)hits / (double)expected.size();
  }

  statsGuard.reset();

  // Timed loop measures latency only, cycling queries for realistic variety.
  // parallelExec runs each request on the TBB task group (intra-query scan /
  // rescore tasks); results are identical either way, only latency moves.
  int32_t queryOrd = 0;
  for (auto _ : state) {
    auto* req = makeKnnBenchReq(helper.getSearchEngine(), "bench_v",
                                queries[(size_t)queryOrd], k, nprobe, cand, exact, groups);
    req->execute(parallelExec);
    std::vector<std::string> ids;
    std::string error;
    bool ok = responseIds(*req, ids, error);
    req->done();
    if (!ok) {
      state.SkipWithError(error.c_str());
      break;
    }
    queryOrd = (queryOrd + 1) % nQueries;
    benchmark::DoNotOptimize(ids);
  }

  // Config/recall counters are identical across threads - average them so
  // threaded runs report the same readable values as single-threaded runs.
  // rate sums iterations across threads over wall time = aggregate QPS.
  using benchmark::Counter;
  state.counters["recall"] = Counter(recallSum / (double)nQueries, Counter::kAvgThreads);
  state.counters["nprobe"] = Counter((double)nprobe, Counter::kAvgThreads);
  state.counters["cand"] = Counter((double)cand, Counter::kAvgThreads);
  state.counters["lists"] = (double)stats.lists.load() / nQueries;
  state.counters["vectors"] = (double)stats.vectors.load() / nQueries;
  state.counters["scanned"] = (double)stats.scanned.load() / nQueries;
  state.counters["extra_bits"] = (double)stats.extraBitEvaluations.load() / nQueries;
  state.counters["gate_rejections"] = (double)stats.gateRejections.load() / nQueries;
  state.counters["retained_peak"] = (double)stats.retainedPeak.load() / nQueries;
  state.counters["retained_terminal"] = (double)stats.retainedTerminal.load() / nQueries;
  state.counters["seed_reads"] = (double)stats.seedReads.load() / nQueries;
  state.counters["remaining_reads"] = (double)stats.remainingReads.load() / nQueries;
  state.counters["bytes_read"] = (double)stats.bytes.load() / nQueries;
  state.counters["rounds"] = (double)stats.rounds.load() / nQueries;
  state.counters["exact"] = exact;
  state.counters["groups"] = groups;
  state.counters["reused"] = Counter(reuseIndex ? 1.0 : 0.0, Counter::kAvgThreads);
  state.counters["k"] = Counter((double)k, Counter::kAvgThreads);
  state.counters["codec"] = Counter((double)codec, Counter::kAvgThreads);
  state.SetLabel(benchCodecName(codec));
  state.counters["nDocs"] = Counter((double)nDocs, Counter::kAvgThreads);
  state.counters["dims"] = Counter((double)dims, Counter::kAvgThreads);
  state.counters["rate"] = Counter(state.iterations(), Counter::kIsRate);
}

void BM_VectorKnnRecall(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  BM_VectorKnnRecallBody(state, /*parallelExec=*/false);
}

// Single-client latency with intra-query parallelism: the (segment,
// list-range) scan tasks and per-segment rescore fan out across idle cores.
// Compare against BM_VectorKnnRecall (serial execution of the same work) for
// the latency win; recall is identical by construction.
void BM_VectorKnnRecallParallel(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  BM_VectorKnnRecallBody(state, /*parallelExec=*/true);
}

// Throughput wrapper: same benchmark at the production defaults, run on
// 1..32 concurrent closed-loop threads.  rate = aggregate QPS.  Registered
// as a separate function so the thread sweep does not multiply the full
// (nprobe, refine, k) grid.
void BM_VectorKnnRecallThreads(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  BM_VectorKnnRecallBody(state, /*parallelExec=*/false);
}

// Saturated-throughput check for intra-query parallelism: under closed-loop
// load every core is already busy, so task fan-out cannot ADD throughput -
// this run exists to confirm the scheduling overhead does not SUBTRACT
// from it relative to BM_VectorKnnRecallThreads.
void BM_VectorKnnRecallThreadsParallel(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  BM_VectorKnnRecallBody(state, /*parallelExec=*/true);
}

// Build-phase cost of the IVF aux index for the codec arg.  Manual timing
// covers ONLY the aux commit (train + encode + serialize) - the marginal cost
// of the ANN index over plain column storage.  Doc indexing wall time is
// reported as a counter for context.  Fixed iteration count: each iteration
// is a full rebuild, so let it be expensive but bounded.
void BM_VectorIvfBuild(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  int64_t nDocs = luxir::unit_tests
      ? LuxirTest::scaleTestWork(240)
      : state.range(1);
  int32_t dims = luxir::unit_tests ? 16 : (int32_t)state.range(2);
  int32_t nClusters = luxir::unit_tests ? 8 : 100;
  int32_t codec = (int32_t)state.range(0);

  IvfBenchGuard guard;
  CollectionHelper helper("main");
  std::vector<int32_t> docsPerSeg = clusteredDocsPerSeg(nDocs, state.range(3));

  double indexDocsSecs = 0;
  for (auto _ : state) {
    // Untimed (for the manual clock): clear, schema, index docs, segment
    // commits.  buildClusteredVectorIndex's final aux commit is what we
    // want isolated, so inline its steps here.
    auto wallStart = std::chrono::steady_clock::now();
    helper.clear();
    installVectorBenchSchema(helper.collection(), dims, api::VectorMetric::L2, codec);
    constexpr int64_t batchSize = 256;
    std::vector<Doc> docs;
    docs.reserve((size_t)batchSize);
    int64_t docId = 0;
    for (int32_t segDocs : docsPerSeg) {
      for (int32_t i = 0; i < segDocs; i++, docId++) {
        docs.push_back(flatdoc("id", "d" + std::to_string(docId),
                               "bench_v", makeClusteredVector(docId, dims, nClusters)));
        if ((int64_t)docs.size() == batchSize) {
          helper.indexAll(docs);
          docs.clear();
        }
      }
      if (!docs.empty()) {
        helper.indexAll(docs);
        docs.clear();
      }
      helper.commit();
    }
    indexDocsSecs += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wallStart).count();

    // Timed: the aux build commit only.
    BenchTimer timer(state);
    helper.commit({"vec.bench_v"});
  }

  state.counters["nDocs"] = (double)nDocs;
  state.counters["dims"] = (double)dims;
  state.counters["segments"] = (double)docsPerSeg.size();
  state.counters["chunkBytes"] = (double)VectorIndexBuilder::ivfAddChunkBytes;
  state.counters["docIndexSecs"] =
      state.iterations() > 0 ? indexDocsSecs / (double)state.iterations() : 0.0;
  state.counters["vecPerSec"] = benchmark::Counter(
      (double)nDocs * (double)state.iterations(), benchmark::Counter::kIsRate);
}

void BM_VectorIvfIncrementalBuild(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  bool aboveThresholdFlush = state.range(0) != 0;
  int32_t dims = luxir::unit_tests ? 16 : 64;
  int32_t nClusters = luxir::unit_tests ? 8 : 100;
  int64_t flushDocs = aboveThresholdFlush
    ? (luxir::unit_tests ? 120 : 25'000)
    : (luxir::unit_tests ? 4 : 128);
  int64_t threshold = luxir::unit_tests
    ? (int64_t)dims * 64
    : 1'000'000;

  IvfBenchGuard guard;
  VectorIndexBuilder::ivfBuildThresholdScanCost = threshold;
  CollectionHelper helper("main");
  std::vector<int32_t> docsPerSeg = luxir::unit_tests
    ? std::vector<int32_t>{120, 120}
    : std::vector<int32_t>{25'000, 25'000};

  double setupSecs = 0;
  int64_t annBuilds = 0;
  for (auto _ : state) {
    auto setupStart = std::chrono::steady_clock::now();
    helper.clear();
    installVectorBenchSchema(helper.collection(), dims, api::VectorMetric::L2);
    constexpr int64_t batchSize = 256;
    std::vector<Doc> docs;
    docs.reserve((size_t)batchSize);
    int64_t docId = 0;
    for (int32_t segDocs : docsPerSeg) {
      for (int32_t i = 0; i < segDocs; i++, docId++) {
        docs.push_back(flatdoc("id", "d" + std::to_string(docId),
                               "bench_v", makeClusteredVector(docId, dims, nClusters)));
        if ((int64_t)docs.size() == batchSize) {
          helper.indexAll(docs);
          docs.clear();
        }
      }
      if (!docs.empty()) {
        helper.indexAll(docs);
        docs.clear();
      }
      helper.commit();
    }
    helper.commit({"vec.bench_v"});
    setupSecs += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - setupStart).count();

    for (int64_t i = 0; i < flushDocs; i++, docId++) {
      docs.push_back(flatdoc("id", "d" + std::to_string(docId),
                             "bench_v", makeClusteredVector(docId, dims, nClusters)));
      if ((int64_t)docs.size() == batchSize) {
        helper.indexAll(docs);
        docs.clear();
      }
    }
    if (!docs.empty()) {
      helper.indexAll(docs);
      docs.clear();
    }

    VectorIndexBuilder::ivfBuildCountForTests.store(0, std::memory_order_relaxed);
    VectorIndexBuilder::ivfMergeBuildCountForTests.store(0, std::memory_order_relaxed);
    BenchTimer timer(state);
    helper.commit({"vec.bench_v"});
    annBuilds += VectorIndexBuilder::ivfBuildCountForTests.load(std::memory_order_relaxed);
  }

  state.counters["flushDocs"] = (double)flushDocs;
  state.counters["aboveThreshold"] = aboveThresholdFlush ? 1.0 : 0.0;
  state.counters["annBuilds"] =
      state.iterations() > 0 ? (double)annBuilds / (double)state.iterations() : 0.0;
  state.counters["setupSecs"] =
      state.iterations() > 0 ? setupSecs / (double)state.iterations() : 0.0;
}

// ---------------------------------------------------------------------------
// Column encoding benchmark.
//
// Exact search (KnnQuery.exact: a full scan of the stored column) over one
// field stored as f32, f16, bf16, sq8, or bit, on a clustered corpus at a
// typical embedding width.  Reports the stored column bytes per vector,
// recall@k of exact search over the encoding against brute-force float32
// ground truth (computed here from the generated vectors in double
// precision; cosine truth for bit / hamming, so it measures what binarizing
// the vectors loses: little signal here, where a cluster's members share
// nearly all their signs), and the serial exact-scan latency (rate = QPS on one
// thread).
void BM_VectorEncodingExact(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  auto encoding = (api::VectorEncoding)state.range(0);
  auto metric = (api::VectorMetric)state.range(1);
  int64_t nDocs = luxir::unit_tests ? LuxirTest::scaleTestWork(240) : 50'000;
  int32_t dims = luxir::unit_tests ? 16 : 768;
  int32_t nClusters = luxir::unit_tests ? 8 : 100;
  int32_t nQueries = luxir::unit_tests ? 4 : 100;
  int32_t k = 10;

  CollectionHelper helper("main");
  helper.clear();
  {
    SchemaBuilder b;
    auto& f = b.field("enc_v");
    f.type = api::FieldDef_::FieldClass::VECTOR;
    f.dims = dims;
    f.metric = metric;
    f.encoding = encoding;
    b.set(helper.collection());
  }

  std::vector<float> all((size_t)nDocs * (size_t)dims);
  std::vector<Doc> docs;
  int64_t nSegs = luxir::unit_tests ? 2 : 4;
  for (int64_t docId = 0; docId < nDocs; docId++) {
    auto v = makeClusteredVector(docId, dims, nClusters);
    std::copy(v.begin(), v.end(), all.begin() + docId * dims);
    docs.push_back(flatdoc("id", "d" + std::to_string(docId), "enc_v", std::move(v)));
    if (docs.size() == 256 || docId + 1 == nDocs) {
      helper.indexAll(docs);
      docs.clear();
    }
    if ((docId + 1) % ((nDocs + nSegs - 1) / nSegs) == 0) helper.commit();
  }
  helper.commit();

  int64_t columnBytes = 0;
  int64_t numVectors = 0;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (auto& seg : reader->segments()) {
    const DecodedFieldRecord* fi = seg.postingsReader().fieldInfo("enc_v");
    if (!fi) continue;
    VectorReader vr(seg.postingsReader(), *fi);
    columnBytes += vr.numVectors() * vr.valueBytes();
    numVectors += vr.numVectors();
  }

  // Brute-force float32 ground truth, higher-is-better scores.
  auto truthScore = [&](const float* q, const float* x) {
    double dot = 0, qq = 0, xx = 0, dist = 0;
    for (int32_t i = 0; i < dims; i++) {
      dot += (double)q[i] * x[i];
      qq += (double)q[i] * q[i];
      xx += (double)x[i] * x[i];
      dist += ((double)q[i] - x[i]) * ((double)q[i] - x[i]);
    }
    if (metric == api::VectorMetric::L2) return -dist;
    if (metric == api::VectorMetric::IP) return dot;
    return dot / std::sqrt(qq * xx);  // cosine, and hamming's reference
  };
  std::vector<std::vector<float>> queries;
  double recallSum = 0;
  for (int32_t q = 0; q < nQueries; q++) {
    queries.push_back(makeClusteredQuery(q, dims, nClusters));
    std::vector<std::pair<double, int64_t>> scored((size_t)nDocs);
    for (int64_t d = 0; d < nDocs; d++) {
      scored[(size_t)d] = {truthScore(queries.back().data(), all.data() + d * dims), d};
    }
    std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    auto* req = makeKnnBenchReq(helper.getSearchEngine(), "enc_v", queries.back(), k,
                                /*nprobe=*/0, /*refineCandidates=*/0, /*exact=*/true);
    req->execute(false);
    std::vector<std::string> ids;
    std::string error;
    bool ok = responseIds(*req, ids, error);
    req->done();
    if (!ok) {
      state.SkipWithError(error.c_str());
      return;
    }
    int32_t hits = 0;
    for (int32_t i = 0; i < k; i++) {
      std::string id = "d" + std::to_string(scored[(size_t)i].second);
      if (std::find(ids.begin(), ids.end(), id) != ids.end()) hits++;
    }
    recallSum += (double)hits / (double)k;
  }

  int32_t queryOrd = 0;
  for (auto _ : state) {
    auto* req = makeKnnBenchReq(helper.getSearchEngine(), "enc_v", queries[(size_t)queryOrd],
                                k, 0, 0, /*exact=*/true);
    req->execute(false);
    std::vector<std::string> ids;
    std::string error;
    bool ok = responseIds(*req, ids, error);
    req->done();
    if (!ok) {
      state.SkipWithError(error.c_str());
      break;
    }
    queryOrd = (queryOrd + 1) % nQueries;
    benchmark::DoNotOptimize(ids);
  }

  state.counters["bytesPerVec"] = numVectors > 0 ? (double)columnBytes / (double)numVectors : 0.0;
  state.counters["columnMB"] = (double)columnBytes / (1024.0 * 1024.0);
  state.counters["recall"] = recallSum / (double)nQueries;
  state.counters["nDocs"] = (double)nDocs;
  state.counters["dims"] = (double)dims;
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

// ---------------------------------------------------------------------------
// Codec comparison on a real embedding corpus.
//
// LUXIR_VECTOR_DATASET names a raw little-endian float32 file of rows
// (LUXIR_VECTOR_DIMS, default 768); the last LUXIR_VECTOR_QUERIES rows
// (default 200) are held-out queries and up to LUXIR_VECTOR_N (default: the
// rest) leading rows are indexed into LUXIR_VECTOR_SEGMENTS (default 4)
// segments under LUXIR_VECTOR_METRIC (l2, ip, cosine; default cosine).
// LUXIR_FORCE_FAISS_RABITQ, when set, uses FAISS's RaBitQ distance computer
// instead of RaBitQScorer, to compare both kernels with one binary.
// LUXIR_RABITQ_ROW_KERNEL, when set, scores 1-bit lists with RaBitQScorer's
// row kernel only, ignoring their block layout; results must not change. Per
// codec it reports the aux build time (train + encode + write over every
// segment), overlay bytes per vector, recall@10 against the exact path, and
// serial single-query latency.  Instances are grouped by codec so the built
// index is reused across (nprobe, cand) points.
struct VectorDataset {
  int32_t dims = 0;
  int64_t nBase = 0;
  int32_t nQueries = 0;
  api::VectorMetric metric = api::VectorMetric::COSINE;
  int32_t segments = 4;
  std::vector<float> data;  // nBase rows, then nQueries rows

  static const VectorDataset* get() {
    static std::optional<VectorDataset> loaded = []() -> std::optional<VectorDataset> {
      const char* path = getenv("LUXIR_VECTOR_DATASET");
      if (path == nullptr) return std::nullopt;
      auto envInt = [](const char* name, int64_t dflt) {
        const char* v = getenv(name);
        return v ? std::stoll(v) : dflt;
      };
      VectorDataset ds;
      ds.dims = (int32_t)envInt("LUXIR_VECTOR_DIMS", 768);
      ds.nQueries = (int32_t)envInt("LUXIR_VECTOR_QUERIES", 200);
      ds.segments = (int32_t)envInt("LUXIR_VECTOR_SEGMENTS", 4);
      std::string metric = getenv("LUXIR_VECTOR_METRIC") ? getenv("LUXIR_VECTOR_METRIC") : "cosine";
      ds.metric = metric == "l2" ? api::VectorMetric::L2
                : metric == "ip" ? api::VectorMetric::IP : api::VectorMetric::COSINE;
      FILE* f = fopen(path, "rb");
      if (f == nullptr) return std::nullopt;
      fseek(f, 0, SEEK_END);
      int64_t rows = (int64_t)ftell(f) / (int64_t)(ds.dims * sizeof(float));
      fseek(f, 0, SEEK_SET);
      ds.nBase = std::min<int64_t>(envInt("LUXIR_VECTOR_N", rows - ds.nQueries), rows - ds.nQueries);
      ds.data.resize((size_t)rows * (size_t)ds.dims);
      size_t got = fread(ds.data.data(), sizeof(float) * (size_t)ds.dims, (size_t)rows, f);
      fclose(f);
      if ((int64_t)got != rows) return std::nullopt;
      // Keep the base prefix and the trailing query rows contiguous.
      std::copy(ds.data.end() - (ptrdiff_t)ds.nQueries * ds.dims, ds.data.end(),
                ds.data.begin() + (ptrdiff_t)ds.nBase * ds.dims);
      ds.data.resize((size_t)(ds.nBase + ds.nQueries) * (size_t)ds.dims);
      return ds;
    }();
    return loaded ? &*loaded : nullptr;
  }

  std::vector<float> row(int64_t i) const {
    return {data.begin() + (ptrdiff_t)i * dims, data.begin() + (ptrdiff_t)(i + 1) * dims};
  }
  std::vector<float> query(int32_t q) const { return row(nBase + q); }
};

std::vector<int32_t> shuffledDocIds(int64_t size, uint64_t seed) {
  std::vector<int32_t> order((size_t)size);
  std::iota(order.begin(), order.end(), 0);
  SplitMix64 rng(seed);
  for (int64_t i = size - 1; i > 0; i--) std::swap(order[(size_t)i], order[(size_t)rng.rint(i + 1)]);
  return order;
}

// Fixed query anchors have exact distance-rank fields. Near/far range
// filters therefore have real vector-space correlation and exact cardinality;
// a shuffled rank field supplies the independent control. Rank fields and
// exact filtered answers are shared across codecs and alpha settings.
struct FilteredVectorCorpus {
  const VectorDataset* dataset = nullptr;
  int64_t size;
  int dims, segments;
  api::VectorMetric metric;
  std::vector<float> synthetic;
  std::vector<std::vector<float>> queries;
  std::vector<std::vector<int32_t>> nearRanks;
  std::vector<int32_t> randomRank;
  std::map<std::pair<int, int>, std::vector<std::vector<std::string>>> truth;

  std::span<const float> row(int64_t i) const {
    const auto& data = dataset ? dataset->data : synthetic;
    return {data.data() + i * dims, (size_t)dims};
  }

  FilteredVectorCorpus() {
    auto env = [](const char* key, int fallback) { const char* v = getenv(key); return v ? std::stoi(v) : fallback; };
    if (!luxir::unit_tests) dataset = VectorDataset::get();
    if (!luxir::unit_tests && getenv("LUXIR_VECTOR_DATASET") && !dataset)
      throw std::runtime_error("cannot read LUXIR_VECTOR_DATASET");
    size = luxir::unit_tests ? 512 : dataset ? dataset->nBase : env("LUXIR_VECTOR_N", 500'000);
    dims = luxir::unit_tests ? 16 : dataset ? dataset->dims : env("LUXIR_VECTOR_DIMS", 128);
    segments = luxir::unit_tests ? 1 : dataset ? dataset->segments : env("LUXIR_VECTOR_SEGMENTS", 1);
    metric = dataset ? dataset->metric : api::VectorMetric::L2;
    // Each anchor adds a rank column and 4*N bytes of setup memory. Bound
    // that cost at 64 columns (1.28 GB of ranks for a 5M-vector corpus).
    int nq = luxir::unit_tests ? 2 : std::min(64, env("LUXIR_FILTERED_QUERIES", 8));
    if (dataset) nq = std::min(nq, dataset->nQueries);
    if (size <= 0 || size > INT32_MAX || dims <= 0 || nq <= 0 || segments <= 0)
      throw std::runtime_error("invalid filtered vector corpus shape");
    int clusters = luxir::unit_tests ? 8 : 100;
    if (!dataset) {
      synthetic.reserve((size_t)size * dims);
      for (int64_t i = 0; i < size; i++) {
        auto v = makeClusteredVector(i, dims, clusters);
        synthetic.insert(synthetic.end(), v.begin(), v.end());
      }
    }
    randomRank.resize((size_t)size);
    auto order = shuffledDocIds(size, 0x2468ace);
    for (int32_t i = 0; i < size; i++) randomRank[(size_t)order[(size_t)i]] = i;
    for (int q = 0; q < nq; q++) {
      queries.push_back(dataset ? dataset->query(q) : makeClusteredQuery(q, dims, clusters));
      const auto& query = queries.back();
      float qnorm = faiss::fvec_inner_product(query.data(), query.data(), dims);
      std::vector<std::pair<float, int32_t>> ranked;
      ranked.reserve((size_t)size);
      for (int32_t i = 0; i < size; i++) {
        auto v = row(i);
        float score = metric == api::VectorMetric::L2 ? -faiss::fvec_L2sqr(query.data(), v.data(), dims)
            : faiss::fvec_inner_product(query.data(), v.data(), dims);
        if (metric == api::VectorMetric::COSINE) {
          float norm = qnorm * faiss::fvec_inner_product(v.data(), v.data(), dims);
          score = norm > 0 ? score / std::sqrt(norm) : 0;
        }
        ranked.emplace_back(score, i);
      }
      std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      auto& ranks = nearRanks.emplace_back((size_t)size);
      for (int32_t i = 0; i < size; i++) ranks[(size_t)ranked[(size_t)i].second] = i;
    }
  }
};

void BM_VectorKnnFiltered(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  static std::optional<FilteredVectorCorpus> corpus;
  if (!corpus) corpus.emplace();
  auto& data = *corpus;
  int codec = (int)state.range(0), permyriad = (int)state.range(1), correlation = (int)state.range(2);
  int64_t selected = std::max((int64_t)1, data.size * permyriad / 10000);
  CollectionHelper helper("filtered_vectors");
  static int builtCodec = -1;
  if (builtCodec != codec) {
    helper.clear();
    installVectorBenchSchema(helper.collection(), data.dims, data.metric, codec);
    std::vector<Doc> docs;
    int64_t perSegment = (data.size + data.segments - 1) / data.segments;
    for (int64_t i = 0; i < data.size; i++) {
      auto v = data.row(i);
      auto doc = flatdoc("id", "d" + std::to_string(i), "bench_v", std::vector<float>(v.begin(), v.end()),
                        "random_i", (int64_t)data.randomRank[(size_t)i], "order_i", i);
      for (size_t q = 0; q < data.queries.size(); q++)
        doc.emplace_back("near" + std::to_string(q) + "_i", (int64_t)data.nearRanks[q][(size_t)i]);
      docs.push_back(std::move(doc));
      bool commit = (i + 1) % perSegment == 0 || i + 1 == data.size;
      if (docs.size() == 256 || commit) { helper.indexAll(docs); docs.clear(); }
      if (commit) helper.commit();
    }
    IvfBenchGuard guard;
    helper.commit({"vec.bench_v"});
    // A separate permutation keeps deletes independent of the random filter.
    const char* deleteEnv = getenv("LUXIR_FILTERED_DELETE_PERMYRIAD");
    if (int deletes = deleteEnv ? std::stoi(deleteEnv) : 0; deletes > 0) {
      std::vector<std::string> ids;
      auto order = shuffledDocIds(data.size, 0x13579bd);
      for (int64_t rank = 0; rank < data.size; rank++)
        if (rank % 10000 < deletes) ids.push_back("d" + std::to_string(order[(size_t)rank]));
      helper.deleteByIds(ids, UpdateMessage::COMMIT);
    }
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    for (const auto& seg : reader->segments()) {
      if (!seg.getAuxReader("vec.bench_v")) {
        state.SkipWithError("filtered benchmark segment has no IVF overlay; increase corpus size");
        return;
      }
    }
    builtCodec = codec;
  }
  SearchOverridesGuard saved(KnnQuery::tuning.filteredCoverageAlpha, KnnQuery::statsForTests, KnnQuery::tuning.routing, KnnQuery::tuning.selector, KnnQuery::tuning.completion,
                             KnnQuery::forceFaissRaBitQ, KnnQuery::rowRaBitQKernel,
                             RaBitQScorer::blockMinRowsOverride);
  KnnQuery::forceFaissRaBitQ = std::getenv("LUXIR_FORCE_FAISS_RABITQ") != nullptr;
  KnnQuery::rowRaBitQKernel = std::getenv("LUXIR_RABITQ_ROW_KERNEL") != nullptr;
  if (const char* minRows = std::getenv("LUXIR_RABITQ_BLOCK_MIN_ROWS"))
    RaBitQScorer::blockMinRowsOverride = (size_t)std::max(0, std::atoi(minRows));
  KnnQuery::tuning.routing = (KnnQuery::Routing)state.range(4);
  KnnQuery::tuning.selector = (KnnPlanner::Selector)state.range(5);
  KnnQuery::tuning.completion = (KnnQuery::Completion)state.range(6);
  KnnQuery::tuning.filteredCoverageAlpha = (double)state.range(3) / 100;
  auto run = [&](int q, bool exact, std::vector<std::string>& ids) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("filtered_vectors").topDocs();
    cur.limit(10).countLimit().fields({"id"});
    cur.rawQuery() = qb::knn(cur.mr(), "bench_v", data.queries[(size_t)q], 10, 0, exact);
    std::string field = correlation == 0 ? "random_i" : correlation == 4 ? "order_i" : "near" + std::to_string(q) + "_i";
    int64_t begin = correlation == 2 ? data.size - selected : correlation == 3 ? (data.size - selected) / 2 : 0;
    cur.filter(qb::range(cur.mr(), field, qb::valI64(cur.mr(), begin), nullptr,
                        nullptr, qb::valI64(cur.mr(), begin + selected)));
    req->execute(false);
    std::string error;
    if (!responseIds(*req, ids, error)) { state.SkipWithError(error.c_str()); return false; }
    return true;
  };
  auto key = std::pair{permyriad, correlation};
  auto it = data.truth.find(key);
  if (it == data.truth.end()) {
    std::vector<std::vector<std::string>> truth(data.queries.size());
    for (int q = 0; q < (int)data.queries.size(); q++) if (!run(q, true, truth[(size_t)q])) return;
    it = data.truth.emplace(key, std::move(truth)).first;
  }
  KnnQuery::statsForTests = nullptr;
  auto exactStart = std::chrono::steady_clock::now();
  for (int q = 0; q < (int)data.queries.size(); q++) {
    std::vector<std::string> ids;
    if (!run(q, true, ids)) return;
  }
  double exactMicros = std::chrono::duration<double, std::micro>(
      std::chrono::steady_clock::now() - exactStart).count() / data.queries.size();
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  double recall = 0;
  for (int q = 0; q < (int)data.queries.size(); q++) {
    std::vector<std::string> ids;
    if (!run(q, false, ids)) return;
    const auto& expected = it->second[(size_t)q];
    int hits = 0;
    for (const auto& id : ids) hits += std::ranges::find(expected, id) != expected.end();
    recall += expected.empty() ? 1.0 : (double)hits / expected.size();
  }
  KnnQuery::statsForTests = nullptr;
  int q = 0;
  for (auto _ : state) {
    std::vector<std::string> ids;
    if (!run(q, false, ids)) break;
    benchmark::DoNotOptimize(ids);
    q = (q + 1) % (int)data.queries.size();
  }
  double queries = (double)data.queries.size();
  state.SetLabel(std::string(benchCodecName(codec)) + "/" + (correlation == 0 ? "independent" : correlation == 1 ? "near" : correlation == 2 ? "far" : correlation == 3 ? "median" : "leading segments"));
  state.counters["planned_exact"] = stats.plannedExact.load() / queries;
  state.counters["planned_ivf"] = stats.plannedIvf.load() / queries;
  state.counters["request_cost"] = KnnQuery::tuning.plannerCosts.requestCost;
  state.counters["predicted_cost"] = stats.predictedCost.load() / queries;
  state.counters["actual_cost"] = stats.modeledActualCost.load() / queries;
  for (size_t i = 0; i < KnnPlanner::NUM_UNITS; i++)
    state.counters["unit_" + std::string(KnnPlanner::unitNames[i])] = stats.costWork[i].load() / queries;
  state.counters["work_listSetups"] = stats.work.listSetups / queries;
  state.counters["work_physicalEntries"] = stats.work.physicalEntries / queries;
  state.counters["work_selectorPasses"] = stats.work.selectorPasses / queries;
  state.counters["work_newListSelectorPasses"] = stats.work.newListSelectorPasses / queries;
  state.counters["work_newListLiveVectors"] = stats.work.newListLiveVectors / queries;
  state.counters["work_depthEntries"] = stats.work.depthEntries / queries;
  state.counters["work_pqScores"] = stats.work.pqScores / queries;
  state.counters["work_oneBitScores"] = stats.work.oneBitScores / queries;
  state.counters["work_blockRows"] = stats.work.blockRows / queries;
  state.counters["work_blockScores"] = stats.work.blockScores / queries;
  state.counters["work_extraBitScores"] = stats.work.extraBitScores / queries;
  state.counters["work_gateRejections"] = stats.work.gateRejections / queries;
  state.counters["work_exactVectors"] = stats.work.exactVectors / queries;
  state.counters["work_domainDocs"] = stats.work.domainDocs / queries;
  state.counters["work_domainProbes"] = stats.work.domainProbes / queries;
  state.counters["work_seedReads"] = stats.work.seedReads / queries;
  state.counters["work_remainingReads"] = stats.work.remainingReads / queries;
  state.counters["work_scoreBytes"] = stats.work.scoreBytes / queries;
  state.counters["work_rankVisits"] = stats.work.rankVisits / queries;
  state.counters["work_sparseMaps"] = stats.work.sparseMaps / queries;
  state.counters["work_multiMaps"] = stats.work.multiMaps / queries;
  state.counters["work_coarseDims"] = stats.work.coarseDims / queries;
  state.counters["work_ivfRounds"] = stats.work.ivfRounds / queries;
  state.counters["work_rounds"] = stats.work.rounds / queries;
  state.counters["work_selectorNone"] = stats.work.selectorNone / queries;
  state.counters["work_selectorBitmap"] = stats.work.selectorBitmap / queries;
  state.counters["work_resolveIdentity"] = stats.work.resolveIdentity / queries;
  state.counters["work_resolveSelect"] = stats.work.resolveSelect / queries;
  state.counters["work_resolveMono"] = stats.work.resolveMono / queries;
  state.counters["work_bitProbes"] = stats.work.bitProbes / queries;
  state.counters["work_allocatorEntries"] = stats.work.allocatorEntries / queries;
  state.counters["switches"] = stats.switches.load() / queries;
  state.counters["work_foldDocs"] = stats.work.foldDocs / queries;
  state.counters["work_foldWords"] = stats.work.foldWords / queries;
  state.counters["folded_eligible"] = stats.foldedEligible.load() / queries;
  state.counters["folded_remaining"] = stats.foldedRemaining.load() / queries;
  state.counters["work_arraySteps"] = stats.work.arraySteps / queries;
  state.counters["exact_us"] = exactMicros;
  state.counters["recall@10"] = recall / queries;
  state.counters["recall_pass"] = recall / queries >= 0.95;
  state.counters["rounds"] = stats.rounds.load() / queries;
  state.counters["codes_visited"] = stats.codesVisited.load() / queries;
  state.counters["selector_passes"] = stats.scanned.load() / queries;
  state.counters["pq_scores"] = stats.pqScores.load() / queries;
  state.counters["one_bit_scores"] = stats.oneBitScores.load() / queries;
  state.counters["extra_bit_scores"] = stats.extraBitEvaluations.load() / queries;
  state.counters["new_list_passes"] = stats.newListSelectorPasses.load() / queries;
  state.counters["depth_entries"] = stats.depthEntries.load() / queries;
  state.counters["list_setups"] = stats.lists.load() / queries;
  state.counters["flat_scores"] = stats.vectorsScored.load() / queries;
  state.counters["domain_docs"] = stats.domainDocsVisited.load() / queries;
  state.counters["terminal_reads"] = stats.terminalReads.load() / queries;
  state.counters["coverage"] = stats.coveredFraction.load() / queries;
  state.counters["target_examined"] = stats.targetExamined.load() / queries;
  state.counters["budget"] = stats.initialBudget.load() / queries;
  state.counters["selectivity"] = (double)selected / data.size;
  state.counters["nBase"] = (double)data.size;
  state.counters["queries"] = queries;
  state.counters["dims"] = data.dims;
}

// The filtered-scan cost of one 32-row block with `rows` selected rows,
// scored by the row kernel from the row codes (arm 0) or whole by the block
// kernel (arm 1), through the block lists' entry point, by the row kernel
// called directly as on row lists (arm 2), or as the threshold of
// RaBitQScorer::blockMinRows picks (arm 3), at `dims` dimensions. The scan walks lists of 704 rows in
// random order, 256 rows (8 blocks) per call as the IVF scan does, over
// `megabytes` of row codes (and as many of blocks): 512 is far beyond the
// last-level cache, 1 stays in L2. The crossover per dimension count sets
// RaBitQScorer::blockMinRows.
void BM_RaBitQBlockDensity(benchmark::State& state) {
  const auto dims = (int32_t)state.range(0);
  const auto selectedRows = (size_t)state.range(1);
  const bool blockArm = state.range(2) == 1, directArm = state.range(2) == 2, measuredArm = state.range(2) == 3;
  const auto megabytes = (size_t)state.range(3);
  constexpr size_t ROWS = RaBitQBlockLayout::ROWS, CHUNK = RaBitQScorer::BLOCK_ROWS, LIST_ROWS = 704;
  RaBitQBlockLayout layout((size_t)dims);
  const size_t codeSize = layout.codeBytes + 2 * sizeof(float);
  // Instances are grouped by corpus, so consecutive ones reuse it.
  static struct Corpus {
    int32_t dims = 0;
    size_t megabytes = 0, lists = 0;
    std::vector<uint8_t> codes, packed;
  } corpus;
  std::mt19937_64 rng(42);
  if (corpus.dims != dims || corpus.megabytes != megabytes) {
    corpus = {};
    corpus.dims = dims;
    corpus.megabytes = megabytes;
    corpus.lists = std::max<size_t>(1, (megabytes << 20) / (LIST_ROWS * codeSize));
    const size_t n = corpus.lists * LIST_ROWS, blocks = n / ROWS;
    corpus.codes.resize(n * codeSize);
    for (size_t r = 0; r < n; r++) {
      uint8_t* code = corpus.codes.data() + r * codeSize;
      for (size_t b = 0; b < layout.codeBytes; b += 8) {
        uint64_t bits = rng();
        std::memcpy(code + b, &bits, std::min<size_t>(8, layout.codeBytes - b));
      }
      float factors[2] = {1.0f + (float)(r % 1000) / 1000, 0.5f + (float)(r % 997) / 2000};
      std::memcpy(code + layout.codeBytes, factors, sizeof(factors));
    }
    corpus.packed.resize(blocks * layout.bytes);
    for (size_t b = 0; b < blocks; b++)
      layout.pack(corpus.codes.data() + b * ROWS * codeSize, codeSize, ROWS, corpus.packed.data() + b * layout.bytes);
  }
  const size_t lists = corpus.lists;
  const uint8_t* codes = corpus.codes.data();
  const uint8_t* packed = corpus.packed.data();
  std::vector<float> query((size_t)dims), centroid((size_t)dims);
  for (auto& v : query) v = (float)(rng() % 2001) / 1000 - 1;
  RaBitQScorer scorer(dims, 4, false, query.data(), RaBitQScorer::Level::BEST, true);
  scorer.setList(centroid.data(), RaBitQScorer::LAZY);
  SearchOverridesGuard saved(RaBitQScorer::blockMinRowsOverride);
  RaBitQScorer::blockMinRowsOverride = measuredArm ? 0 : blockArm ? 1 : ROWS + 1;
  // Selection patterns: `selectedRows` distinct rows per block.
  constexpr size_t PATTERNS = 64;
  std::vector<std::array<uint16_t, CHUNK>> patterns(PATTERNS);
  for (auto& pattern : patterns) {
    size_t at = 0;
    for (size_t b = 0; b < CHUNK / ROWS; b++) {
      std::array<uint16_t, ROWS> order;
      for (size_t j = 0; j < ROWS; j++) order[j] = (uint16_t)j;
      std::shuffle(order.begin(), order.end(), rng);
      std::sort(order.begin(), order.begin() + (long)selectedRows);
      for (size_t j = 0; j < selectedRows; j++) pattern[at++] = (uint16_t)(b * ROWS + order[j]);
    }
  }
  std::array<uint16_t, CHUNK / ROWS + 1> starts;
  for (size_t b = 0; b < starts.size(); b++) starts[b] = (uint16_t)(b * selectedRows);
  std::vector<uint32_t> listOrder(lists);
  for (size_t i = 0; i < lists; i++) listOrder[i] = (uint32_t)i;
  std::shuffle(listOrder.begin(), listOrder.end(), rng);
  alignas(64) float out[CHUNK];
  size_t list = 0, begin = 0, pattern = 0, chunks = 0;
  float sink = 0;
  for (auto _ : state) {
    size_t row = (size_t)listOrder[list] * LIST_ROWS + begin;
    size_t count = std::min(CHUNK, LIST_ROWS - begin) / ROWS * selectedRows;
    if (directArm) scorer.score(codes + row * codeSize, codeSize, patterns[pattern].data(), count, out);
    else scorer.score(codes + row * codeSize, codeSize, packed + row / ROWS * layout.bytes,
                      patterns[pattern].data(), starts.data(), count / selectedRows, out);
    sink += out[0];
    chunks += count / selectedRows;
    pattern = (pattern + 1) % PATTERNS;
    if ((begin += CHUNK) >= LIST_ROWS) { begin = 0; list = (list + 1) % lists; }
  }
  benchmark::DoNotOptimize(sink);
  // real_time / blocks is the cost of one block.
  state.counters["blocks"] = (double)chunks / (double)std::max<int64_t>(1, state.iterations());
  state.counters["working_set_mb"] = (double)(corpus.codes.size() + (blockArm ? corpus.packed.size() : 0)) / (1 << 20);
}

void BM_VectorAnnDataset(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  ForceIvfGuard forceIvf;
  SearchOverridesGuard savedKernel(KnnQuery::forceFaissRaBitQ, KnnQuery::rowRaBitQKernel);
  KnnQuery::forceFaissRaBitQ = std::getenv("LUXIR_FORCE_FAISS_RABITQ") != nullptr;
  KnnQuery::rowRaBitQKernel = std::getenv("LUXIR_RABITQ_ROW_KERNEL") != nullptr;
  const VectorDataset* ds = VectorDataset::get();
  if (skipBenchIfDataMissing(state, ds != nullptr, "LUXIR_VECTOR_DATASET")) return;
  int32_t codec = (int32_t)state.range(0);
  int32_t nprobe = (int32_t)state.range(1);
  int32_t cand = (int32_t)state.range(2);
  constexpr int32_t k = 10;

  CollectionHelper helper("main");
  static int32_t builtCodec = -1;
  static double buildSecs = 0;
  static double overlayBytes = 0;
  static int32_t overlaySegments = 0;
  static std::vector<std::vector<std::string>> truth;
  if (builtCodec != codec) {
    helper.clear();
    installVectorBenchSchema(helper.collection(), ds->dims, ds->metric, codec);
    int64_t perSeg = (ds->nBase + ds->segments - 1) / ds->segments;
    std::vector<Doc> docs;
    for (int64_t i = 0; i < ds->nBase; i++) {
      docs.push_back(flatdoc("id", "d" + std::to_string(i), "bench_v", ds->row(i)));
      if ((int64_t)docs.size() == 512 || i + 1 == ds->nBase) {
        helper.indexAll(docs);
        docs.clear();
      }
      if ((i + 1) % perSeg == 0 || i + 1 == ds->nBase) helper.commit();
    }
    // Production build policy and schema settings; only the aux commit is timed.
    auto start = std::chrono::steady_clock::now();
    helper.commit({"vec.bench_v"});
    buildSecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    overlayBytes = 0;
    overlaySegments = 0;
    for (const auto& seg : helper.getIndexWriter()->stats(true).segmentStats) {
      for (const auto& overlay : seg.overlays) overlayBytes += (double)overlay.bytes;
      overlaySegments += seg.overlays.empty() ? 0 : 1;
    }
    builtCodec = codec;
    if (truth.empty()) {
      for (int32_t q = 0; q < ds->nQueries; q++) {
        auto* req = makeKnnBenchReq(helper.getSearchEngine(), "bench_v", ds->query(q), k,
                                    /*nprobe=*/0, /*refineCandidates=*/0, /*exact=*/true);
        req->execute(false);
        std::vector<std::string> ids;
        std::string error;
        bool ok = responseIds(*req, ids, error);
        req->done();
        if (!ok) {
          state.SkipWithError(error.c_str());
          return;
        }
        truth.push_back(std::move(ids));
      }
    }
  }

  std::vector<std::vector<float>> queries;
  for (int32_t q = 0; q < ds->nQueries; q++) queries.push_back(ds->query(q));
  KnnQuery::Stats stats;
  std::optional<SearchOverridesGuard<KnnQuery::Stats*>> statsGuard;
  statsGuard.emplace(KnnQuery::statsForTests);
  KnnQuery::statsForTests = &stats;
  double recallSum = 0;
  // Ids and score bits across all queries: equal digests mean equal results.
  uint64_t resultsDigest = 0;
  {
    for (int32_t q = 0; q < ds->nQueries; q++) {
      auto* req = makeKnnBenchReq(helper.getSearchEngine(), "bench_v", queries[(size_t)q], k,
                                  nprobe, cand, false, false, true);
      req->execute(false);
      std::vector<std::string> ids;
      std::string error;
      bool ok = responseIds(*req, ids, error);
      if (ok) {
        for (const auto& id : ids) resultsDigest = resultsDigest * 131 + (uint32_t)java_string_hashcode(id);
        const auto& docs = std::get<api::DocList>((*req->responses[0]->proto.ops.find("q"))->kind);
        for (float score : std::get<api::ColFloat>(docs.columns.find("_score_")->kind).v) resultsDigest = resultsDigest * 131 + std::bit_cast<uint32_t>(score);
      }
      req->done();
      if (!ok) {
        state.SkipWithError(error.c_str());
        return;
      }
      int32_t hits = 0;
      for (const auto& id : ids) hits += std::ranges::count(truth[(size_t)q], id) > 0 ? 1 : 0;
      recallSum += (double)hits / (double)truth[(size_t)q].size();
    }
  }
  statsGuard.reset();

  int32_t queryOrd = 0;
  std::vector<double> latencies;
  for (auto _ : state) {
    auto queryStart = std::chrono::steady_clock::now();
    auto* req = makeKnnBenchReq(helper.getSearchEngine(), "bench_v", queries[(size_t)queryOrd],
                                k, nprobe, cand);
    req->execute(false);
    std::vector<std::string> ids;
    std::string error;
    bool ok = responseIds(*req, ids, error);
    req->done();
    if (!ok) {
      state.SkipWithError(error.c_str());
      break;
    }
    queryOrd = (queryOrd + 1) % ds->nQueries;
    benchmark::DoNotOptimize(ids);
    latencies.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queryStart).count());
  }

  state.SetLabel(benchCodecName(codec));
  if (!latencies.empty()) {
    std::ranges::sort(latencies);
    state.counters["p50_us"] = latencies[latencies.size() / 2];
    state.counters["p99_us"] = latencies[latencies.size() * 99 / 100];
  }
  double queryCount = (double)ds->nQueries;
  state.counters["list_setups"] = stats.lists.load() / queryCount;
  state.counters["one_bit_scores"] = stats.oneBitScores.load() / queryCount;
  state.counters["block_rows"] = (double)stats.work.blockRows / queryCount;
  state.counters["terminal_reads"] = stats.terminalReads.load() / queryCount;
  state.counters["results_digest"] = (double)(resultsDigest & (((uint64_t)1 << 48) - 1));
  state.counters["recall"] = recallSum / (double)ds->nQueries;
  state.counters["unsupported_floors"] = (double)stats.unsupportedFloors.load();
  state.counters["unsupported_floor_shortfall"] = (double)stats.unsupportedFloorShortfall.load();
  state.counters["buildSecs"] = buildSecs;
  state.counters["bytesPerVec"] = overlayBytes / (double)ds->nBase;
  state.counters["overlaySegs"] = (double)overlaySegments;
  state.counters["nBase"] = (double)ds->nBase;
  state.counters["dims"] = (double)ds->dims;
  state.counters["nprobe"] = (double)nprobe;
  state.counters["cand"] = (double)cand;
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

// Segment layout cost on a real corpus under production routing: the corpus
// (LUXIR_VECTOR_DATASET, as for BM_VectorAnnDataset) is indexed into the
// log-merge shape LUXIR_VECTOR_SHAPE (CollectionHelper::calcSegSizes,
// factor 10, largest tier first; "1" is one segment, "1999" a top segment
// with three full tiers below it) with merges off and the production build
// and routing policy. Reports CPU per query (process CPU, so pool workers
// count), recall@10 against exact, and the per-query exact/IVF work split.
// LUXIR_VECTOR_NPROBE pins the effort (0 = default). Args: max_parallel and
// Tuning::segmentMinListScale in hundredths.
void BM_VectorKnnLayout(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  const VectorDataset* ds = VectorDataset::get();
  if (skipBenchIfDataMissing(state, ds != nullptr, "LUXIR_VECTOR_DATASET")) return;
  int32_t maxParallel = (int32_t)state.range(0);
  int32_t nprobe = std::getenv("LUXIR_VECTOR_NPROBE") ? std::atoi(std::getenv("LUXIR_VECTOR_NPROBE")) : 0;
  constexpr int32_t k = 10;
  std::string shape = std::getenv("LUXIR_VECTOR_SHAPE") ? std::getenv("LUXIR_VECTOR_SHAPE") : "1";
  int32_t codec = std::getenv("LUXIR_VECTOR_CODEC") ? std::atoi(std::getenv("LUXIR_VECTOR_CODEC")) : RABITQ1;

  // Built once per process and never destroyed: static destruction after
  // the node's pools are gone hangs the process at exit.
  static CollectionHelper* helper = nullptr;
  static std::vector<int32_t> docsPerSeg;
  static std::vector<std::vector<std::string>> truth;
  static double buildSecs = 0;
  static int32_t overlaySegs = 0;
  // Build-floor experiments: LUXIR_RABITQ_FLOOR and LUXIR_IVF_SCAN_COST_FLOOR
  // override the overlay training floor and the N * dims build threshold.
  SearchOverridesGuard<int64_t, int64_t> floors{
      VectorIndexBuilder::ivfRaBitQMinTrainingVectors, VectorIndexBuilder::ivfBuildThresholdScanCost};
  SearchOverridesGuard<double> minLists{KnnQuery::tuning.segmentMinListScale};
  KnnQuery::tuning.segmentMinListScale = (double)state.range(1) / 100;
  if (const char* v = std::getenv("LUXIR_RABITQ_FLOOR")) VectorIndexBuilder::ivfRaBitQMinTrainingVectors = std::atoll(v);
  if (const char* v = std::getenv("LUXIR_IVF_SCAN_COST_FLOOR")) VectorIndexBuilder::ivfBuildThresholdScanCost = std::atoll(v);
  if (!helper) {
    helper = new CollectionHelper("main");
    helper->getIndexWriter()->setMergeFactor(100000);
    installVectorBenchSchema(helper->collection(), ds->dims, ds->metric, codec);
    CollectionHelper::calcSegSizes(ds->nBase, 10, shape, docsPerSeg);
    auto start = std::chrono::steady_clock::now();
    int64_t row = 0;
    std::vector<Doc> docs;
    for (int32_t segDocs : docsPerSeg) {
      for (int32_t i = 0; i < segDocs; i++, row++) {
        docs.push_back(flatdoc("id", "d" + std::to_string(row), "bench_v", ds->row(row)));
        if (docs.size() == 512) { helper->indexAll(docs); docs.clear(); }
      }
      if (!docs.empty()) { helper->indexAll(docs); docs.clear(); }
      helper->commit({"vec.bench_v"});
    }
    buildSecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (const auto& seg : helper->getIndexWriter()->stats(true).segmentStats)
      overlaySegs += seg.overlays.empty() ? 0 : 1;
    for (int32_t q = 0; q < ds->nQueries; q++) {
      auto* req = makeKnnBenchReq(helper->getSearchEngine(), "bench_v", ds->query(q), k, 0, 0, true);
      req->execute(false);
      std::vector<std::string> ids;
      std::string error;
      bool ok = responseIds(*req, ids, error);
      req->done();
      if (!ok) { state.SkipWithError(error.c_str()); return; }
      truth.push_back(std::move(ids));
    }
  }

  std::vector<std::vector<float>> queries;
  for (int32_t q = 0; q < ds->nQueries; q++) queries.push_back(ds->query(q));
  KnnQuery::Stats stats;
  double recallSum = 0;
  {
    SearchOverridesGuard<KnnQuery::Stats*> statsGuard(KnnQuery::statsForTests);
    KnnQuery::statsForTests = &stats;
    for (int32_t q = 0; q < ds->nQueries; q++) {
      auto* req = makeKnnBenchReq(helper->getSearchEngine(), "bench_v", queries[(size_t)q], k, nprobe);
      req->execute(maxParallel);
      std::vector<std::string> ids;
      std::string error;
      bool ok = responseIds(*req, ids, error);
      req->done();
      if (!ok) { state.SkipWithError(error.c_str()); return; }
      int32_t hits = 0;
      for (const auto& id : ids) hits += std::ranges::count(truth[(size_t)q], id) > 0 ? 1 : 0;
      recallSum += (double)hits / (double)truth[(size_t)q].size();
    }
  }

  auto cpuNow = []() {
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
  };
  int32_t queryOrd = 0;
  std::vector<double> latencies;
  double cpuStart = cpuNow();
  for (auto _ : state) {
    auto queryStart = std::chrono::steady_clock::now();
    auto* req = makeKnnBenchReq(helper->getSearchEngine(), "bench_v", queries[(size_t)queryOrd], k, nprobe);
    req->execute(maxParallel);
    std::vector<std::string> ids;
    std::string error;
    bool ok = responseIds(*req, ids, error);
    req->done();
    if (!ok) { state.SkipWithError(error.c_str()); break; }
    queryOrd = (queryOrd + 1) % ds->nQueries;
    benchmark::DoNotOptimize(ids);
    latencies.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queryStart).count());
  }
  double cpuUs = cpuNow() - cpuStart;

  if (!latencies.empty()) {
    state.counters["cpu_us"] = cpuUs / (double)latencies.size();
    std::ranges::sort(latencies);
    state.counters["p50_us"] = latencies[latencies.size() / 2];
  }
  double nq = (double)ds->nQueries;
  state.counters["recall"] = recallSum / nq;
  state.counters["segments"] = (double)docsPerSeg.size();
  state.counters["smallest"] = docsPerSeg.empty() ? 0 : (double)docsPerSeg.back();
  state.counters["overlaySegs"] = (double)overlaySegs;
  state.counters["exact_vecs"] = (double)stats.vectorsScored.load() / nq;
  state.counters["codes"] = (double)stats.oneBitScores.load() / nq;
  state.counters["lists"] = (double)stats.lists.load() / nq;
  state.counters["terminal_reads"] = (double)stats.terminalReads.load() / nq;
  state.counters["coarse_dims"] = (double)stats.work.coarseDims / nq;
  state.counters["ivf_segs"] = (double)stats.plannedIvf.load() / nq;
  state.counters["exact_segs"] = (double)stats.plannedExact.load() / nq;
  state.counters["buildSecs"] = buildSecs;
}

}  // namespace

TUNING_BENCHMARK(BM_VectorKnnLayout)->ArgNames({"maxp", "minlist"})
    ->Args({1, 0})->Args({1, 50})->Args({0, 50})->Args({-1, 50})
    ->UseRealTime()->MinTime(2.0);

// Real-corpus codec comparison (see BM_VectorAnnDataset); needs
// LUXIR_VECTOR_DATASET, so it is a measurement-only benchmark.
static void datasetSweep(benchmark::Benchmark* b, int64_t codec) {
  for (int64_t nprobe : {0, 32, 64, 128}) {
    for (int64_t cand : {0, 200, 500}) b->Args({codec, nprobe, cand});
  }
}
TUNING_BENCHMARK(BM_VectorAnnDataset)->ArgNames({"codec", "nprobe", "cand"})
    ->Apply([](benchmark::Benchmark* b) {
      datasetSweep(b, RABITQ1);
      b->Args({RABITQ1, 1 << 30, 0}); // nprobe beyond any nlist: a full scan.
      datasetSweep(b, RABITQ2);
      datasetSweep(b, RABITQ4);
      datasetSweep(b, PQ);
      datasetSweep(b, PQ_D8);
    })->UseRealTime()->MinTime(2.0);

TUNING_BENCHMARK(BM_RaBitQBlockDensity)->ArgNames({"dims", "rows", "arm", "mb"})
    ->Apply([](benchmark::Benchmark* b) {
      for (int64_t mb : {512, 1}) for (int64_t dims : {128, 384, 768, 960, 1536})
        for (int64_t rows : {1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32})
          for (int64_t arm : {0, 1, 2, 3}) b->Args({dims, rows, arm, mb});
    })->UseRealTime();

// Plain BENCHMARK: manual time is incompatible with the UseRealTime() that
// LUXIR_BENCHMARK appends.
BENCHMARK(BM_VectorIvfBuild)->ArgNames({"codec", "nDocs", "dims", "segments"})
    ->Args({RABITQ1, 50'000, 64, 4})->Args({PQ, 50'000, 64, 4})->Args({RABITQ4, 50'000, 64, 4})
    // Both training and add exceed the production 16 MiB transform chunk.
    ->Args({RABITQ1, 50'000, 128, 1})->Args({PQ, 50'000, 128, 1})
    ->UseManualTime()->Iterations(3);
// Production-shaped corpora for build-parallelism measurements: at 768 dims
// L2 PQ takes M=32 (24-wide sub-vectors), the BLAS encoding path, and every
// GEMM step is far above FAISS's BLAS threshold.  Compare against
// LUXIR_BENCH_IVF_MIN_ROWS=1000000000 (serial GEMMs on the calling thread).
TUNING_BENCHMARK(BM_VectorIvfBuild)->ArgNames({"codec", "nDocs", "dims", "segments"})
    ->Args({PQ, 300'000, 768, 1})->Args({RABITQ1, 300'000, 768, 1})
    ->UseManualTime()->Iterations(2);
BENCHMARK(BM_VectorIvfIncrementalBuild)->ArgName("aboveThresholdFlush")
    ->Arg(0)->Arg(1)->UseManualTime()->Iterations(3);

// The default filtered coverage exponent, in hundredths.
constexpr int FILTERED_ALPHA100 = 25;

LUXIR_BENCHMARK(BM_VectorKnnFiltered)->ArgNames({"codec", "permyriad", "correlation", "alpha100", "mode", "selector", "completion"})
    ->Apply([](benchmark::Benchmark* b) {
      for (int codec : {PQ, RABITQ2, RABITQ1}) for (int selectivity : {100, 1000})
        for (int correlation : {0, 1, 2, 3}) b->Args({codec, selectivity, correlation, FILTERED_ALPHA100, 0, 0, 0});
      for (int codec : {PQ, RABITQ2, RABITQ1}) for (int selector : {1, 2})
        b->Args({codec, 1000, 0, FILTERED_ALPHA100, 1, selector, 1});
      for (int codec : {PQ, RABITQ2, RABITQ1}) b->Args({codec, 1000, 2, FILTERED_ALPHA100, 1, 0, 0});
      // A filter matching every document.
      for (int codec : {PQ, RABITQ1}) b->Args({codec, 10000, 0, FILTERED_ALPHA100, 0, 0, 0});
    });

TUNING_BENCHMARK(BM_VectorKnnFiltered)->UseRealTime()->ArgNames({"codec", "permyriad", "correlation", "alpha100", "mode", "selector", "completion"})
    ->Apply([](benchmark::Benchmark* b) {
      for (int codec : {PQ, RABITQ2, RABITQ1})
        for (int selectivity : {1, 3, 10, 30, 100, 300, 1000, 3000})
          for (int correlation : {0, 1, 2, 3, 4}) {
            for (int alpha : {0, 25, 50, 100}) b->Args({codec, selectivity, correlation, alpha, 1, 0, 1});
            b->Args({codec, selectivity, correlation, FILTERED_ALPHA100, 0, 0, 0});
            b->Args({codec, selectivity, correlation, FILTERED_ALPHA100, 0, 0, 1});
            b->Args({codec, selectivity, correlation, FILTERED_ALPHA100, 1, 0, 0});
            b->Args({codec, selectivity, correlation, FILTERED_ALPHA100, 2, 0, 0});
            for (int selector : {1, 2}) b->Args({codec, selectivity, correlation, FILTERED_ALPHA100, 1, selector, 1});
          }
    });

// Forced IVF over an independent filter, by pass rate and by the share of a
// PQ block that must pass before it is scored in place rather than compacted
// (33 never scores in place, 32 only when every row passes).
void BM_VectorKnnPqInPlace(benchmark::State& state) {
  SearchOverridesGuard saved(KnnQuery::tuning.pqInPlace32nds);
  KnnQuery::tuning.pqInPlace32nds = (int)state.range(7);
  BM_VectorKnnFiltered(state);
}

TUNING_BENCHMARK(BM_VectorKnnPqInPlace)->UseRealTime()
    ->ArgNames({"codec", "permyriad", "correlation", "alpha100", "mode", "selector", "completion", "in_place_32nds"})
    ->Apply([](benchmark::Benchmark* b) {
      for (int codec : {PQ, PQ_D8})
        for (int selectivity : {1000, 5000, 8750, 9000, 9400, 9600, 9800, 9900, 9990})
          for (int cutoff : {33, 32, 31, 30, 28, 16}) b->Args({codec, selectivity, 0, FILTERED_ALPHA100, 1, 2, 1, cutoff});
    });

LUXIR_BENCHMARK(BM_VectorKnnFlatDomain)->ArgNames({"shape", "basis_points", "arm"})
    ->Apply([](benchmark::Benchmark* b) {
      for (int shape : {0, 1, 2}) for (int density : {1, 10, 100, 1000, 5000, 10000})
        for (int arm : {0, 1}) b->Args({shape, density, arm});
    });

LUXIR_BENCHMARK(BM_VectorKnnExactFlat)->ArgNames({"nDocs", "dims", "mode"})
    ->Apply([](benchmark::Benchmark* b) {
      // At least two flatScanTaskGrainValues ranges at either width.
      for (auto [nDocs, dims] : {std::pair{200'000, 128}, std::pair{100'000, 1024}})
        for (int mode : {1, 0, -1, 2}) b->Args({nDocs, dims, mode});
    });

LUXIR_BENCHMARK_CAPTURE(BM_VectorKnn, single_column, false, false)->Arg(50'000);
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnn, single_ivf, false, true)->Arg(50'000);
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnn, multi_column, true, false)->Arg(50'000);
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnn, multi_ivf, true, true)->Arg(50'000);
// Deepen-latency point: the skew corpus (see makeVectorDoc) makes round-1
// collapse underfill the doc target, forcing depth rounds (folds counter
// == 1).  IVF-only: the flat column engine doc-collapses during its scan
// and so never deepens on multiplicity.
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnn, multi_ivf_skew, true, true, true)->Arg(50'000);

// Two sweeps over (nprobe, refine); 0 = production default for either knob.
// nprobe sweep at default refine: breadth axis, up to exhaustive-over-lists.
// refine sweep at default nprobe: candidate-selection axis (the 2026-06
// IVF+PQ measurements showed the recall ceiling is refine-bound, not
// probe-bound).  The (exhaustive, 160) point checks how close the ceiling
// gets to 1.0 when both knobs are generous.  Registered per codec, grouped so
// consecutive instances reuse the built index.
static void recallSweep(benchmark::Benchmark* b, int64_t codec) {
  b->Args({0, 0, 10, codec})->Args({1, 0, 10, codec})->Args({4, 0, 10, codec})
    ->Args({16, 0, 10, codec})->Args({64, 0, 10, codec})->Args({1 << 20, 0, 10, codec})
    ->Args({0, 10, 10, codec})->Args({0, 80, 10, codec})->Args({0, 100, 10, codec})
    ->Args({0, 120, 10, codec})->Args({0, 140, 10, codec})->Args({0, 160, 10, codec})
    ->Args({1 << 20, 160, 10, codec})
    // k sweep at default nprobe/refine: checks the affine sizing across k.
    // Note recall granularity is 1/(16*k): coarse at k=1.
    ->Args({0, 0, 1, codec})->Args({0, 0, 100, codec})->Args({0, 0, 1000, codec});
}
LUXIR_BENCHMARK(BM_VectorKnnRecall)->Apply(forceIvfBenchmark)->ArgNames({"nprobe", "cand", "k", "codec"})
    ->Apply([](benchmark::Benchmark* b) {
      recallSweep(b, RABITQ1);
      recallSweep(b, PQ);
    });

// Parallel-execution latency points: default knobs, a wide-breadth probe
// (more selected lists = more scan tasks), and a deep-k pool (bigger
// rescore buckets).
LUXIR_BENCHMARK(BM_VectorKnnRecallParallel)->Apply(forceIvfBenchmark)->ArgNames({"nprobe", "cand", "k", "codec"})
    ->Args({0, 0, 10, RABITQ1})->Args({16, 0, 10, RABITQ1})->Args({1 << 20, 0, 10, RABITQ1})
    ->Args({0, 0, 1000, RABITQ1});

// encoding: 0 = f32, 1 = f16, 2 = bf16, 3 = sq8, 4 = bit; metric: 1 = l2,
// 2 = ip, 3 = cosine, 4 = hamming (bit only).
LUXIR_BENCHMARK(BM_VectorEncodingExact)->ArgNames({"encoding", "metric"})
    ->ArgsProduct({{0, 1, 2, 3}, {1, 2, 3}})->Args({4, 4});

LUXIR_BENCHMARK(BM_VectorKnnRecallThreads)->Apply(forceIvfBenchmark)->ArgNames({"nprobe", "cand", "k", "codec"})
    ->Args({0, 0, 10, RABITQ1})->ThreadRange(1, 32);
LUXIR_BENCHMARK(BM_VectorKnnRecallThreadsParallel)->Apply(forceIvfBenchmark)->ArgNames({"nprobe", "cand", "k", "codec"})
    ->Args({0, 0, 10, RABITQ1})->ThreadRange(1, 32);

// Matched query-path cells: same clustered corpus, explicit probe and pool
// budgets. Exact requests use the column while sharing the PQ-built fixture.
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnnRecallBody, pq_serial, false)->Apply(forceIvfBenchmark)
    ->ArgNames({"nprobe", "cand", "k", "codec"})->Args({4, 160, 10, PQ});
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnnRecallBody, pq_parallel, true)->Apply(forceIvfBenchmark)
    ->ArgNames({"nprobe", "cand", "k", "codec"})->Args({4, 160, 10, PQ});
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnnRecallBody, flat_serial, false, true)->Apply(forceIvfBenchmark)
    ->ArgNames({"nprobe", "cand", "k", "codec"})->Args({4, 160, 10, PQ});
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnnRecallBody, flat_parallel, true, true)->Apply(forceIvfBenchmark)
    ->ArgNames({"nprobe", "cand", "k", "codec"})->Args({4, 160, 10, PQ});
LUXIR_BENCHMARK_CAPTURE(BM_VectorKnnRecallBody, rabitq_groups, false, false, true)->Apply(forceIvfBenchmark)
    ->ArgNames({"nprobe", "cand", "k", "codec"})->Args({4, 160, 10, RABITQ1});
