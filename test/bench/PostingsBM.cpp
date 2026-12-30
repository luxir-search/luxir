// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "test/TestReadScope.h"
#include "bench/luxir_bench.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SegmentTest.h"
#include "luxir/reader/PostingsReader.h"

/* Results of postings reading before position blocks are supported (just reading vints directly,
 * without decoding into intermediate array:
Load Average: 0.33, 0.20, 0.13
----------------------------------------------------------------------------
Benchmark                                  Time             CPU   Iterations
----------------------------------------------------------------------------
BM_blockDecode/SimpleCodec              7.84 ns         7.84 ns     89575561
BM_blockDecode/FastPFor                  697 ns          697 ns      1009853
BM_blockDecode/SIMDFastPFor              659 ns          659 ns      1064500
BM_blockDecode/SIMDFastPForDelta1        680 ns          680 ns      1016907
BM_readAllPositions                      403 ns          403 ns      1775818 ndoc=10 npos=120
(a few more runs yielded CPU time of 415,406,412,412)
 This is faster than a block decode?! Is some of the calculation being moved outside of the loop or eliminated???
 No, even creating a new random index each time, it came out to 663ns

 For clang 11 (instead of gcc 10.2), it looks more like this:
 Benchmark                                  Time             CPU   Iterations
----------------------------------------------------------------------------
BM_blockDecode/SimpleCodec              7.60 ns         7.60 ns     91480782
BM_blockDecode/FastPFor                  467 ns          467 ns      1506020
BM_blockDecode/SIMDFastPFor              446 ns          446 ns      1575341
BM_blockDecode/SIMDFastPForDelta1        494 ns          494 ns      1421284
BM_readAllPositions                      479 ns          479 ns      1498213 ndoc=10 npos=120

 TODO: is there a compilation issue with gcc here?  Normally it's faster than clang, so being so much slower
 is something to look into!

===================================== performance progression ===========================================
1: simple code that didn't handle blocks and decoded vints directly (no intermediate decode buffer): ~410ns
2: moving to always using a pos buffer (but still no block decoding): ~620ns
3: implementing block position decoding: ~1050ns (for 128 positions as opposed to previous 120)
BM_readAllPositions                     1041 ns         1041 ns       680326 ndoc=8 npos=128
****************/

/**** Block Doc Decoding:
 As a baseline, the simple vint decoding w/o a buffer shown below is fast:
   int32_t nextDoc() {
    if (docsSize != 0) {
      uint32_t doccode = docIs.readVint();
      if ((doccode & 0x01)==1) {tfreq = 1;}
      else {tfreq = docIs.readVint();}
      posOrdStart = cumulativeTermFreq;
      cumulativeTermFreq += tfreq;
      auto docDelta = doccode >> 1;
      docid += docDelta;
    }
    return docid;
  }
Anywhere from 425ns to 450ns for decoding 127 docs while skipping positions:
BM_Postings/readDocsTail                 446 ns          438 ns      1628727 docs=127 pos=0 terms=1

 */

// percentReadPos is the percentage of documents for which we decide to read it's positions.
// pass 0 to just read documents or 100 to always read positions.
static void BM_Postings(benchmark::State& state, int nTerms, int nDocs, int nPosPerDoc, int percentReadPos=100) {
  luxir::test::TestReadScope reads;

  // std::cout << "BM_Postings START" << std::endl;

  auto seg = std::make_unique<luxir::SegmentTest>();

  if (!luxir::unit_tests) {
    seg->r.init(1);  // keep seed the same for performance benchmark
  }

  seg->initWriter();
  seg->addFields(false, 1, nTerms, nDocs, nPosPerDoc);
  seg->initReader();
  seg->addFields(true, 1, nTerms, nDocs, nPosPerDoc);  // verify reading

  uint64_t tterms=0, tdocs=0, tpos=0;
  // std::cout << "\tBM_Postings starting for loop" << std::endl;
  uint64_t iter = 0;
  for (auto _ : state) {
    iter++;
    if (luxir::unit_tests) {
      // Under clang debug, if we pause timing, it causes things to get very slow.

      // std::cout << "\tBM_Postings PauseTiming" << std::endl;
      // state.PauseTiming();  // PauseTiming and ResumeTiming are very slow (~200ns)! Don't use in conjunction with anything fast!
      // add a new different index each time if we are running unit tests
      // seg = std::make_unique<luxir::SegmentTest>();
      // seg->r.init(luxir::LuxirTest::rng());
      seg->initWriter();
      seg->addFields(false, 1, nTerms, nDocs, nPosPerDoc);
      seg->initReader();
      //      state.ResumeTiming();
      // std::cout << "\tBM_Postings ResumeTiming" << std::endl;
    }

    uint64_t fingerprint = 1;
    benchmark::DoNotOptimize( std::tie(fingerprint, tterms, tdocs, tpos) = seg->readFingerprint(percentReadPos) );
    // benchmark::DoNotOptimize(fingerprint); // this causes fingerprint to be 0???? (when I tie'd directly to seg.readFingerprint()) compiler bug?
    benchmark::ClobberMemory();
    if (percentReadPos >= 100) {
      ASSERT_EQ(seg->fingerprint, fingerprint);
      ASSERT_EQ(nTerms * nDocs * nPosPerDoc, tpos);
    }
    ASSERT_EQ(tdocs, nDocs * nTerms);
    ASSERT_EQ(tterms, nTerms);
    // std::cout << "\tterms=" << tterms << " docs=" << tdocs << " pos=" << tpos << std::endl;
  }

  state.counters["terms"] = tterms;
  state.counters["docs"] = tdocs;
  state.counters["pos"] = tpos;

  // std::cout << "\tBM_Postings END iter=" << iter << std::endl;
  luxir::unused(iter);
}



BENCHMARK_CAPTURE(BM_Postings, readTailPos, 1, 8, luxir::Postings::POSITIONS_BLOCK_SIZE/8-1);      // read non-block encoded positions (tail)
BENCHMARK_CAPTURE(BM_Postings, readBlockPos, 1, 8, luxir::Postings::POSITIONS_BLOCK_SIZE/8);      // read positions when they are block encoded
BENCHMARK_CAPTURE(BM_Postings, readDocsTail, 1, luxir::Postings::DOCS_BLOCK_SIZE-1, 2, 0);        // read non-block encoded documents (tail)
BENCHMARK_CAPTURE(BM_Postings, readDocsBlock, 1, luxir::Postings::DOCS_BLOCK_SIZE, 2, 0);
BENCHMARK_CAPTURE(BM_Postings, readDocsBlockPos, 1, luxir::Postings::DOCS_BLOCK_SIZE, 2, 100);
BENCHMARK_CAPTURE(BM_Postings, readPulsedDoc, luxir::Postings::TERMS_BLOCK_SIZE-1, 1, 1, 0);
BENCHMARK_CAPTURE(BM_Postings, readPulsedPos, luxir::Postings::TERMS_BLOCK_SIZE-1, 1, 1, 100);

// Query-level postings benchmarks: long disjunctions of the kind an agent or
// LLM writes (15-30 terms), and high-fanout membership filters of the kind a
// permission check produces. The fingerprint covers hit count, doc ids and
// score bits, so it must be unchanged by any execution-path optimization that
// promises exact scores.
namespace {

constexpr int32_t kVocabulary = 10'000;
constexpr int32_t kGroups = 100'000;
// A namespace longer than the 8-byte sort key of a membership list.
constexpr std::string_view kScope = "tenant-42/role:";

// Log-uniform ranks approximate a Zipf vocabulary: rank 0 is in most docs and
// the tail is rare.
int32_t zipfRank(luxir::SplitMix64& r) {
  double u = (double) r.rint(1 << 30) / (double) (1 << 30);
  return std::min(kVocabulary - 1, (int32_t) std::pow((double) kVocabulary, u) - 1);
}

void buildTextCorpus(luxir::test::CollectionHelper& helper, int32_t nDocs) {
  helper.clear();
  auto iw = helper.getIndexWriter();
  auto& inverter = iw->obtainInverter();
  auto& id = inverter.getIndexHandler("id");
  auto& body = inverter.getIndexHandler("body_w");
  auto& acl = inverter.getIndexHandler("acl_s");
  auto& scope = inverter.getIndexHandler("scope_s");
  std::string text;
  for (int32_t doc = 0; doc < nDocs; doc++) {
    luxir::SplitMix64 r(doc);
    inverter.startDoc();
    id.index(inverter, std::to_string(doc));
    int32_t length = 10 + (int32_t) r.rint(40);
    text.clear();
    for (int32_t i = 0; i < length; i++) {
      text.append("t").append(std::to_string(zipfRank(r))).append(" ");
    }
    body.index(inverter, text);
    std::string group = std::to_string(r.rint(kGroups));
    acl.index(inverter, "g" + group);
    scope.index(inverter, std::string(kScope) + group);
    inverter.finishDoc();
  }
  iw->releaseInverter(inverter, true);
  helper.commit();
}

// Terms spread from common to rare, deterministic for a given count.
std::string longQuery(int32_t terms) {
  std::string query;
  double step = std::log(2000.0) / terms;
  int32_t previous = 0;
  for (int32_t i = 0; i < terms; i++) {
    int32_t rank = std::max(previous + 1, (int32_t) std::exp(step * (i + 1)));
    previous = rank;
    query.append("t").append(std::to_string(rank)).append(" ");
  }
  return query;
}

// One term in most docs and `rare` terms in few: once the common term stops
// being essential, the windows hold only a handful of postings.
std::string commonAndRareQuery(int32_t rare) {
  std::string query = "t1 ";
  for (int32_t i = 0; i < rare; i++) {
    query.append("t").append(std::to_string(3000 + 500 * i)).append(" ");
  }
  return query;
}

enum class Shape { TOPK, COUNT, ANY_OF, ANY_OF_SCOPED, FILTERED, COMMON_AND_RARE };

void BM_PostingsQuery(benchmark::State& state, Shape shape) {
  const int32_t fanout = (int32_t) state.range(0);
  const int32_t nDocs = luxir::unit_tests ? 2000 : 2'000'000;

  luxir::test::CollectionHelper helper;
  static int32_t builtDocs = 0;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  int64_t indexedDocs = 0;
  for (auto& segment : reader->segments()) {
    indexedDocs += segment.postingsReader().maxDoc();
  }
  if (builtDocs != nDocs || indexedDocs != nDocs) {
    buildTextCorpus(helper, nDocs);
    builtDocs = nDocs;
  }

  const std::string query = shape == Shape::COMMON_AND_RARE
      ? commonAndRareQuery(fanout)
      : longQuery(shape == Shape::FILTERED ? 20 : fanout);
  const bool scoped = shape == Shape::ANY_OF_SCOPED;
  std::vector<std::string> groups;
  luxir::SplitMix64 r(17);
  for (int32_t i = 0; i < fanout; i++) {
    groups.push_back((scoped ? std::string(kScope) : "g") + std::to_string(r.rint(kGroups)));
  }

  uint64_t fingerprint = 0;
  uint64_t found = 0;
  int32_t runs = 0;
  for (auto _ : state) {
    auto req = luxir::test::localReq(luxir::LuxirTest::luxirNode->getSearchEngine());
    req->collection("main");
    auto& top = req->topDocs("q");
    namespace api = luxir::api;
    auto anyOf = [&]() {
      auto& mr = top.mr();
      api::Query q;
      auto& arm = q.kind.emplace<api::AnyOfQuery>();
      arm.field = api::build::arenaStr(mr, scoped ? "scope_s" : "acl_s");
      auto* sequence = api::build::allocMessage<api::Val>(mr);
      auto& list = sequence->kind.emplace<api::ArrVal>();
      api::Val* values = api::build::allocArray(list.v, groups.size(), mr);
      for (size_t i = 0; i < groups.size(); i++) {
        values[i].kind = api::build::arenaStr(mr, groups[i]);
      }
      arm.values = sequence;
      return q;
    };
    switch (shape) {
      case Shape::TOPK:
      case Shape::COMMON_AND_RARE:
        top.matchQuery("body_w", query).getScores();
        break;
      case Shape::COUNT:
        top.matchQuery("body_w", query).getScores().countLimit();
        break;
      case Shape::ANY_OF:
      case Shape::ANY_OF_SCOPED:
        top.rawQuery() = anyOf();
        top.countLimit();
        break;
      case Shape::FILTERED:
        top.matchQuery("body_w", query).filter(anyOf()).getScores();
        break;
    }
    if (shape == Shape::ANY_OF || shape == Shape::ANY_OF_SCOPED) {
      top.limit(10).fields({"id"});
    } else {
      top.limit(10).fields({"id", "_score_"});
    }
    // Serial: parallel score summation order can move the last bit of a score.
    req->execute(1);

    const auto* docs = req->responses[0]->proto.ops.at("q")->docList();
    uint64_t fp = (uint64_t) docs->found.value_or(0);
    const auto& ids = std::get<luxir::api::ColStr>(docs->columns.at("id").kind);
    for (const auto& value : ids.v) {
      for (char c : value) fp = fp * 31 + (uint8_t) c;
    }
    if (const auto* column = docs->columns.find("_score_")) {
      for (float score : std::get<luxir::api::ColFloat>(column->kind).v) {
        fp = fp * 31 + std::bit_cast<uint32_t>(score);
      }
    }
    benchmark::DoNotOptimize(fp);
    // Repeating a filtered query can move the last bit of a score on its third
    // run, so compare only once warm.
    if (++runs > 3) {
      EXPECT_EQ(fingerprint, fp);
    }
    fingerprint = fp;
    found = (uint64_t) docs->found.value_or(0);
  }
  state.counters["fp"] = (double) (fingerprint % 1'000'000'007ULL);
  state.counters["found"] = (double) found;
}

}  // namespace

BENCHMARK_CAPTURE(BM_PostingsQuery, longOrTopK, Shape::TOPK)
    ->Arg(3)->Arg(15)->Arg(20)->Arg(30)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK_CAPTURE(BM_PostingsQuery, longOrCount, Shape::COUNT)
    ->Arg(15)->Arg(30)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK_CAPTURE(BM_PostingsQuery, anyOfUnion, Shape::ANY_OF)
    ->Arg(64)->Arg(512)->Arg(4096)->Arg(32768)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK_CAPTURE(BM_PostingsQuery, filteredLongOr, Shape::FILTERED)
    ->Arg(64)->Arg(512)->Arg(4096)->Arg(32768)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK_CAPTURE(BM_PostingsQuery, anyOfScopedUnion, Shape::ANY_OF_SCOPED)
    ->Arg(4096)->Arg(32768)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK_CAPTURE(BM_PostingsQuery, commonAndRareTopK, Shape::COMMON_AND_RARE)
    ->Arg(2)->Arg(3)->Arg(5)->UseRealTime()->Unit(benchmark::kMicrosecond);
