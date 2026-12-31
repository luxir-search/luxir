// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/codec/NumColumnPoints.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/index/Inverter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/reader/MonotonicPoints.h"
#include "gtest/gtest.h"
#include "test/CanonicalJson.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"
#include <algorithm>
#include <array>
#include <format>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "luxir/index/IntColWriter.h"
#include "test/NumericCorpora.h"
#include "luxir/search/ops/DomainIter.h"

using namespace luxir;
using namespace luxir::test;

// The persisted leaf visit orders against an independent oracle: a stable
// sort of leaf ids by zone.min ascending, and by zone.max descending, so ties
// keep ascending leaf order.
static void expectLeafVisitOrders(const IntColReader& reader) {
  const auto& meta = reader.leafMeta();
  int64_t leaves = meta.numLeafZones();
  for (bool byMax : {false, true}) {
    std::vector<int64_t> oracle((size_t)leaves);
    std::iota(oracle.begin(), oracle.end(), 0);
    std::stable_sort(oracle.begin(), oracle.end(), [&](int64_t a, int64_t b) {
      NumBlockZone za = meta.leafZone(a);
      NumBlockZone zb = meta.leafZone(b);
      return byMax ? za.max > zb.max : za.min < zb.min;
    });
    for (int64_t rank = 0; rank < leaves; rank++) {
      int64_t leaf = byMax ? meta.leafByMaxDescending(rank)
                           : meta.leafByMinAscending(rank);
      EXPECT_EQ(oracle[(size_t)rank], leaf) << "byMax=" << byMax
                                            << " rank=" << rank;
    }
  }
}

// How far a sketch may read from a rank `fromEnd` inside a tail: the points
// are spaced by up to 1/32 of their distance from the end, and thinning moves
// the rank read at the next one by up to 1/SKETCH_TOLERANCE of its own.
static double sketchTailTolerance(double fromEnd) {
  double next = fromEnd + fromEnd / 32;
  return std::max(1.0, next + next / NumColumnFormat::SKETCH_TOLERANCE - fromEnd);
}

// The persisted value sketch against the sorted values: ranks strictly
// increase from 0 to n - 1 and values never decrease; within SKETCH_TAIL of
// either end every point holds its rank's exact value, and the sketch counts
// the values below any value there within sketchTailTolerance. Returns the
// sorted values.
static std::vector<int64_t> expectValueSketch(
    const IntColReader& reader, std::span<const int64_t> values) {
  constexpr int64_t kTail = NumColumnFormat::SKETCH_TAIL;
  std::vector<int64_t> sorted(values.begin(), values.end());
  std::sort(sorted.begin(), sorted.end());
  int64_t n = (int64_t)sorted.size();
  auto sketch = reader.leafMeta().valueSketch();
  EXPECT_EQ(n, sketch.values());
  if (n == 0) {
    EXPECT_TRUE(sketch.empty());
    return sorted;
  }
  EXPECT_EQ(0, sketch.point(0).rank);
  EXPECT_EQ(n - 1, sketch.point(sketch.size() - 1).rank);
  for (int64_t i = 0; i < sketch.size(); i++) {
    auto p = sketch.point(i);
    if (i > 0) {
      auto q = sketch.point(i - 1);
      EXPECT_LT(q.rank, p.rank) << "i=" << i;
      EXPECT_LE(q.value, p.value) << "i=" << i;
    }
    if (p.rank < kTail || p.rank >= n - kTail) {
      EXPECT_EQ(sorted[(size_t)p.rank], p.value) << "rank=" << p.rank;
    }
  }
  for (int64_t rank = 0; rank < n; rank++) {
    int64_t fromEnd = std::min(rank, n - 1 - rank);
    if (fromEnd >= kTail || (rank > 0 && sorted[(size_t)rank] == sorted[(size_t)rank - 1])) continue;
    EXPECT_NEAR((double)rank, sketch.countBelow(sorted[(size_t)rank]),
                sketchTailTolerance((double)fromEnd)) << "rank=" << rank;
  }
  return sorted;
}

class IntColTest : public LuxirTest {
protected:



  void addIntFields(TestIndex& testIndex, std::vector<FieldAndValues>& fieldsValues) {
    std::vector<int64_t> docs;

    int idx = -1;
    for (auto& fv : fieldsValues) {
      idx++;
      fv.testField.startIndexing();
      auto id = fv.ids->intVal();
      if (id.has_value()) {
        docs.push_back((*id << 32) | idx);  // combination of docid and field number
      }
    }

    Inverter& inverter = testIndex.getInverter();

    std::make_heap(docs.begin(), docs.end(), std::greater());  // use std::greater() to turn this into a min heap

    while (docs.size() > 0) {
      // std::cout << "first=" << *docs.begin() << " last=" << docs.back() << std::endl;
      std::pop_heap(docs.begin(), docs.end(), std::greater());
      auto min = docs.back();
      docs.pop_back();
      // std::cout << "min=" << min << std::endl;

      auto doc = (int32_t)(min>>32);
      idx = (int32_t)min;


      auto val = fieldsValues[idx].values->intVal();
      if (val.has_value()) {
        inverter.setDoc(doc);
        fieldsValues[idx].testField.add(doc, *val);
        inverter.finishDoc();  // will we ever need this, or just remove it?

        auto nextDoc = fieldsValues[idx].ids->intVal();
        if (nextDoc.has_value()) {
          docs.push_back((*nextDoc << 32) | idx);
          std::push_heap(docs.begin(), docs.end(), std::greater());
        }
      }
    }
  }

  void verifyField(FieldAndValues& fv) {
    fv.ids->init();
    fv.values->init();
    fv.testField.startReading();

    for(;;) {
      auto seqId = fv.ids->intVal();
      auto seqVal = fv.values->intVal();
      if (!seqId.has_value() || !seqVal.has_value()) break;
      auto doc = fv.testField.nextDoc();
      auto val = fv.testField.val();
      EXPECT_EQ(seqId, doc);
      EXPECT_EQ(seqVal, val);
    }
    auto doc = fv.testField.nextDoc();
    EXPECT_EQ(doc, -1);  // for now...
  }

  void verifyIntFields(TestIndex& testIndex, std::vector<FieldAndValues>& fieldsValues) {
    unused(testIndex);
    for (auto& fv : fieldsValues) {
      verifyField(fv);
    }
  }

};


TEST_F(IntColTest, basic) {
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_i");
    f.startIndexing();
    f.add(0, 5);
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(5, f.val());
    ASSERT_EQ(-1, f.nextDoc());
  }

  // now test sparse
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_i");
    f.startIndexing();
    f.add(100000, 5);
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(100000, f.nextDoc());
    ASSERT_EQ(5, f.val());
    ASSERT_EQ(-1, f.nextDoc());
  }
}

// test min/max column metadata
TEST_F(IntColTest, minMaxValues) {
  TestIndex testIndex;
  TestField f(testIndex, "foo_i");
  f.startIndexing();
  
  f.add(0, 100);
  f.add(1, -50);
  f.add(2, 200);
  f.add(3, 0);
  f.add(4, -100);
  f.add(5, 150);
  
  testIndex.flush();
  f.startReading();
  f.nextSegment();
  
  const auto* bounds = f.fieldInfo().scalarBounds();
  ASSERT_NE(nullptr, bounds);
  EXPECT_EQ((field_parts::ScalarBounds{-100, 200}), *bounds);
  
  ASSERT_EQ(0, f.nextDoc());
  ASSERT_EQ(100, f.val());
  ASSERT_EQ(1, f.nextDoc());
  ASSERT_EQ(-50, f.val());
  ASSERT_EQ(2, f.nextDoc());
  ASSERT_EQ(200, f.val());
  ASSERT_EQ(3, f.nextDoc());
  ASSERT_EQ(0, f.val());
  ASSERT_EQ(4, f.nextDoc());
  ASSERT_EQ(-100, f.val());
  ASSERT_EQ(5, f.nextDoc());
  ASSERT_EQ(150, f.val());
  ASSERT_EQ(-1, f.nextDoc());
}

TEST_F(IntColTest, minMaxSingleValue) {
  TestIndex testIndex;
  TestField f(testIndex, "foo_i");
  f.startIndexing();
  
  // Add a single value
  f.add(0, 42);
  
  testIndex.flush();
  f.startReading();
  f.nextSegment();
  
  // Min and max should both be 42
  ASSERT_NE(f.colReader, nullptr);
  const auto* bounds = f.fieldInfo().scalarBounds();
  ASSERT_NE(nullptr, bounds);
  EXPECT_EQ((field_parts::ScalarBounds{42, 42}), *bounds);
}

// Blocks whose value range crosses 2^31 (or the full int64 span) used to
// overflow the writer's signed 32-bit delta math; deltas are unsigned and
// both writer and readers must zero-extend them (see IntColWriter::addBlock).
TEST_F(IntColTest, wideRangeBlock) {
  // range just over 2^31, gcd 1: compressed 32-bit-delta path
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_i");
    f.startIndexing();
    f.add(0, 2000000000);
    f.add(1, -2000000000);
    f.add(2, 1500000001);  // odd value forces gcd=1
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(2000000000, f.val());
    ASSERT_EQ(1, f.nextDoc());
    ASSERT_EQ(-2000000000, f.val());
    ASSERT_EQ(2, f.nextDoc());
    ASSERT_EQ(1500000001, f.val());
    ASSERT_EQ(-1, f.nextDoc());
  }

  // range exceeding int64: uncompressed 64-bit path
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_i");
    f.startIndexing();
    f.add(0, std::numeric_limits<int64_t>::max());
    f.add(1, std::numeric_limits<int64_t>::min());
    f.add(2, 7);
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(std::numeric_limits<int64_t>::max(), f.val());
    ASSERT_EQ(1, f.nextDoc());
    ASSERT_EQ(std::numeric_limits<int64_t>::min(), f.val());
    ASSERT_EQ(2, f.nextDoc());
    ASSERT_EQ(7, f.val());
    ASSERT_EQ(-1, f.nextDoc());
  }

  // range exceeding int64 but compressible thanks to a large gcd (2^62):
  // delta * gcd exceeds int64 on decode and must be done in unsigned math
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_i");
    f.startIndexing();
    f.add(0, int64_t(1) << 62);
    f.add(1, -(int64_t(1) << 62));
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(int64_t(1) << 62, f.val());
    ASSERT_EQ(1, f.nextDoc());
    ASSERT_EQ(-(int64_t(1) << 62), f.val());
    ASSERT_EQ(-1, f.nextDoc());
  }
}

TEST_F(IntColTest, linearRankBoundsProofs) {
  constexpr int64_t MIN = std::numeric_limits<int64_t>::min();
  constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
  auto check = [&](std::vector<int64_t> values) {
    for (bool descending : {false, true}) {
      if (descending) std::reverse(values.begin(), values.end());
      std::vector<uint64_t> quotients;
      auto plan = NumColumnFormat::planBlock(values, quotients);
      plan.info.setPayload(0, plan.bits);
      ASSERT_TRUE(plan.info.linearFit());
      SCOPED_TRACE(::testing::Message() << "count=" << values.size()
          << " descending=" << descending << " gcd=" << plan.info.gcd
          << " min=" << plan.zone.min);
      std::vector<int64_t> edges = {MIN, MAX};
      for (size_t rank : {(size_t)0, values.size() / 2, values.size() - 1}) {
        int64_t value = values[rank];
        edges.push_back(value);
        if (value != MIN) edges.push_back(value - 1);
        if (value != MAX) edges.push_back(value + 1);
      }
      bool sawInside = false;
      bool sawOutside = false;
      for (int64_t edge : edges) {
        for (auto [lo, hi] : std::array<std::pair<int64_t, int64_t>, 4>{{
                 {edge, edge}, {MIN, edge}, {edge, MAX}, {MAX, MIN}}}) {
          auto bounds = NumColumnFormat::linearRankBounds(
              plan.info, values.front(), (uint32_t)values.size(), lo, hi);
          ASSERT_TRUE(bounds);
          ASSERT_LE(bounds->checkBegin, bounds->insideBegin);
          ASSERT_LE(bounds->insideBegin, bounds->insideEnd);
          ASSERT_LE(bounds->insideEnd, bounds->checkEnd);
          ASSERT_LE(bounds->checkEnd, values.size());
          for (uint32_t rank = 0; rank < values.size(); rank++) {
            bool match = lo <= values[rank] && values[rank] <= hi;
            bool inside = bounds->insideBegin <= rank && rank < bounds->insideEnd;
            bool outside = rank < bounds->checkBegin || rank >= bounds->checkEnd;
            ASSERT_FALSE(match && outside) << "rank=" << rank << " lo=" << lo << " hi=" << hi;
            ASSERT_FALSE(inside && !match) << "rank=" << rank << " lo=" << lo << " hi=" << hi;
            sawInside |= inside;
            sawOutside |= outside && lo <= hi;
          }
        }
      }
      EXPECT_TRUE(sawInside);
      EXPECT_TRUE(sawOutside);
    }
  };
  check({0, 10, 20, 30, 40});  // zero residual width
  check({MIN, MIN, MIN + 2, MIN + 3});  // wrapped base
  for (uint32_t count : {4u, 127u, 129u, 513u, NumColumnFormat::BLOCK_SIZE}) {
    for (uint64_t gcd : {1ULL, 1000ULL, 1ULL << 47}) {
      int64_t span = (int64_t)(gcd * ((count - 1) * 15 / 2 + (count - 1) % 3));
      for (int64_t base : {MIN, (int64_t)0, MAX - span}) {
        std::vector<int64_t> values(count);
        for (uint32_t rank = 0; rank < count; rank++) {
          values[rank] = (int64_t)((__int128)base
              + (__int128)gcd * (rank * 15 / 2 + rank % 3));
        }
        check(std::move(values));
      }
    }
  }
}

// Use the same fit and encoder, with full sorting and no cost bounds on
// the dictionary or on any split of the patched frame.
TEST_F(IntColTest, numericPlannerMatchesUnprunedCandidates) {
  using Format = NumColumnFormat;
  using Planner = NumBlockPlanner;
  RAMDir dir;
  auto encode = [&](const char* name, auto plan, auto& payload, auto values, auto& quotients) {
    auto file = dir.createFile(name);
    OutputStream out(file.get());
    NumBlockCodec::write(out, 0, values, plan, quotients, &payload);
    out.close();
    dir.finishFile(*file);
    auto in = dir.openFile(name);
    OperationReadScope reads;
    auto bytes = reads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::CONTROL).whole());
    return std::pair{plan.info, std::string(bytes.begin(), bytes.end())};
  };
  SplitMix64 rng(2824);
  for (int trial = 0; trial < 240; ++trial) {
    SCOPED_TRACE(trial);
    int n = std::array{127, 128, 129, 255, 256, 257}[trial % 6];
    int family = trial / 6 % 4;
    int64_t gcd = std::array{1, 3, 64}[trial / 24 % 3];
    int64_t edge = 1 + trial / 6 % 3;
    std::vector<int64_t> values(n);
    for (int i = 0; i < n; ++i) {
      int64_t v;
      switch (family) {
      case 0: v = i + (int64_t)(rng() % (n / 2 + edge)); break;
      case 1: v = std::array<int64_t, 4>{0, 1, 2, 14 + edge}[rng() % 4]; break;
      default: v = 25 + (int64_t)(rng() % (13 + edge)); break;
      }
      values[i] = -101 + gcd * v;
    }
    if (family >= 2) {
      values[n / 3] = -101;
      values[n / 2] = -101 + gcd * (62 + edge);
      if (family == 3) {
        for (int i = 0; i < n / 8 + edge - 2; ++i) values[i] = -101;
        std::shuffle(values.begin(), values.end(), std::mt19937(trial));
      }
    }
    // These distributions rule out RUNS, and the integer domain rules out ALP.
    ASSERT_GT(BlockRuns::countRuns(std::span<const int64_t>(values)) * Planner::RUNS_MIN_LENGTH, (uint32_t)n);
    std::vector<uint64_t> q;
    Planner::Payload actualPayload, referencePayload;
    auto actual = Format::planBlock(values, q);
    auto reference = actual;
    std::span<const uint64_t> quotients(q);
    auto fit = *LinearFit::evaluate(quotients, 0, 0, Format::SLOPE_SHIFT);
    auto linear = LinearFit::planLinearFit(quotients, Format::SLOPE_SHIFT);
    if (linear && linear->bits + Format::MIN_LINEAR_BITS_SAVED <= fit.bits) fit = *linear;
    reference.fit = fit;
    reference.bits = fit.bits;
    reference.info.scaledSlope = fit.scaledSlope;
    reference.info.baseBits = (uint64_t)reference.zone.min + reference.info.gcd * (uint64_t)fit.intercept;
    EXPECT_EQ(reference.bits, actual.bits);
    EXPECT_EQ(reference.info.scaledSlope, actual.info.scaledSlope);
    EXPECT_EQ(reference.info.baseBits, actual.info.baseBits);

    if (n >= (int)Planner::MIN_CODEC_BLOCK) {
      auto sorted = values;
      std::ranges::sort(sorted);
      auto& dict = referencePayload.dict;
      std::ranges::unique_copy(sorted, std::back_inserter(dict));
      uint64_t forCost = (uint64_t)n * fit.bits;
      uint64_t best = forCost;
      auto wins = [&](uint64_t cost, uint64_t savings) {
        return cost < best && cost + n * savings <= forCost;
      };
      int dictBits = std::bit_width(dict.size() - 1);
      uint64_t dictCost = (uint64_t)n * dictBits + 64 * dict.size();
      if (dict.size() >= 2 && dict.size() <= Planner::MAX_DICT_SIZE &&
          wins(dictCost, Planner::DICT_MIN_SAVED_BITS)) {
        best = dictCost;
        reference.kind = NumBlockKind::DICT;
        reference.bits = (uint8_t)dictBits;
        reference.info = {0, 0, dict.size(), 0};
      }
      auto step = actual.info.gcd;
      int64_t lo = 0, hi = 0;
      for (int patches = 1; patches <= std::min(n / 8, (int)Planner::MAX_PATCHES); ++patches) {
        for (int left = 0; left <= patches; ++left) {
          int64_t a = sorted[left], b = sorted[n - 1 - patches + left];
          int bits = std::bit_width(((uint64_t)b - (uint64_t)a) / step);
          uint64_t cost = (uint64_t)n * bits + patches * Planner::EXCEPTION_BITS;
          if (!wins(cost, Planner::PATCHED_MIN_SAVED_BITS)) continue;
          best = cost;
          lo = a;
          hi = b;
          reference.kind = NumBlockKind::FOR_PATCHED;
          reference.bits = (uint8_t)bits;
        }
      }
      for (int i = 0; i < n; ++i) {
        auto v = values[i];
        if (reference.kind == NumBlockKind::DICT) {
          referencePayload.slots.push_back(std::ranges::lower_bound(dict, v) - dict.begin());
        } else if (reference.kind == NumBlockKind::FOR_PATCHED) {
          bool exception = v < lo || v > hi;
          referencePayload.slots.push_back(exception ? 0 : ((uint64_t)v - (uint64_t)lo) / step);
          if (exception) {
            referencePayload.positions.push_back((uint16_t)i);
            referencePayload.exceptions.push_back(v);
          }
        }
      }
      if (reference.kind == NumBlockKind::FOR_PATCHED) {
        reference.info = {0, (uint64_t)lo, step, (int64_t)referencePayload.positions.size()};
      }
    }
    Planner::plan(values, actual, Format::ValueDomain::INT, actualPayload);
    auto [got, bytes] = encode("actual", actual, actualPayload, std::span(values), q);
    auto [want, expected] = encode("reference", reference, referencePayload, std::span(values), q);
    EXPECT_EQ(want.offsetAndBits, got.offsetAndBits);
    EXPECT_EQ(want.baseBits, got.baseBits);
    EXPECT_EQ(want.gcd, got.gcd);
    EXPECT_EQ(want.scaledSlope, got.scaledSlope);
    EXPECT_TRUE(bytes == expected);
    dir.deleteFile("actual");
    dir.deleteFile("reference");
  }
}

TEST_F(IntColTest, residualBoundsProofs) {
  constexpr int64_t MIN = std::numeric_limits<int64_t>::min();
  constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
  auto check = [&](std::span<const int64_t> values) {
    std::vector<uint64_t> quotients;
    auto plan = NumColumnFormat::planBlock(values, quotients);
    plan.info.setPayload(0, plan.bits);
    ASSERT_TRUE(plan.info.residualComparable());
    EXPECT_FALSE(plan.info.linearFit());
    std::vector<int64_t> edges = {MIN, MAX};
    for (int64_t value : values) {
      edges.push_back(value);
      if (value != MIN) edges.push_back(value - 1);
      if (value != MAX) edges.push_back(value + 1);
    }
    for (int64_t edge : edges) {
      for (auto [lo, hi] : std::array<std::pair<int64_t, int64_t>, 4>{{
               {edge, edge}, {MIN, edge}, {edge, MAX}, {MAX, MIN}}}) {
        auto bounds = NumColumnFormat::residualBounds(plan.info, lo, hi);
        for (size_t rank = 0; rank < values.size(); rank++) {
          EXPECT_EQ(lo <= values[rank] && values[rank] <= hi,
                    bounds.lower <= quotients[rank] && quotients[rank] <= bounds.upper)
              << "rank=" << rank << " lo=" << lo << " hi=" << hi;
        }
      }
    }
  };
  for (uint8_t bits : {0, 1, 32}) {
    for (uint64_t gcd : {1ULL, 1000ULL, 1ULL << 32}) {
      __int128 span = (__int128)gcd * ((1ULL << bits) - 1);
      for (int64_t base : {MIN, (int64_t)((__int128)MAX - span)}) {
        int64_t last = (int64_t)((__int128)base + span);
        int64_t middle = bits == 0 ? base : (int64_t)((__int128)base + gcd);
        check(std::array<int64_t, 5>{base, last, middle, last, base});
      }
    }
  }
  check(std::array<int64_t, 3>{MIN, MAX, MIN});  // gcd == UINT64_MAX
  NumBlockInfo info;
  for (uint8_t bits : {(uint8_t)33, NumBlockInfo::MAX_PACKED_BITS, NumBlockInfo::RAW_BITS}) {
    info.setPayload(0, bits);
    EXPECT_FALSE(info.residualComparable());
    EXPECT_EQ(bits <= NumBlockInfo::MAX_PACKED_BITS, info.forPacked());
    EXPECT_FALSE(NumColumnFormat::linearRankBounds(info, 0, 1, MIN, MAX));
  }
  info.scaledSlope = 1;
  EXPECT_FALSE(info.linearFit());
  info.setPayload(0, NumBlockInfo::MAX_PACKED_BITS);
  info.gcd = std::numeric_limits<uint64_t>::max();
  EXPECT_FALSE(NumColumnFormat::linearRankBounds(info, 0, 1, MIN, MAX));
}

TEST_F(IntColTest, DenseNumericPointBlocks) {
  constexpr int blockSize = NumColumnFormat::BLOCK_SIZE;
  RAMDir dir;
  auto file = dir.createFile("numeric-points");
  OutputStream out(file.get());
  IntColWriter writer(out, true);
  SplitMix64 rng(17);
  std::vector<int64_t> values;
  for (int i = 0; i < 5 * blockSize + 103; ++i) {
    int64_t value = 0;
    switch (i / blockSize) {
      case 0: value = i == 0 ? INT64_MIN : (i == 1 ? INT64_MAX : (int64_t)rng()); break;
      case 1: value = (int64_t)(rng() & 7); break;
      case 2: value = (int64_t)(rng() & ((1ULL << 54) - 1)); break;
      case 3: value = i * 300 + i % 3 * 3; break;
      case 4: value = i * 300; break;
      case 5: value = (int64_t)(rng() & 7); break;
    }
    writer.addInt64(value);
    values.push_back(value);
  }
  auto encoded = writer.finish();
  out.close();
  dir.finishFile(*file);
  auto in = dir.openFile("numeric-points");
  OperationReadScope scope;
  auto image = scope.scope.pin(ReadPart(*in, 0, in->size(), PartKind::CONTROL).whole());
  auto bytes = image.subspan(encoded.columnLoc, encoded.blocksBytes);
  auto index = image.subspan(encoded.columnLoc + encoded.columnMetaOff, encoded.indexBytes);
  NumColumn full(bytes.data(), index.data(), (int64_t)values.size());
  EXPECT_EQ(64, full.blockInfo(0).bits());
  EXPECT_EQ(3, full.blockInfo(1).bits());
  EXPECT_GT(full.blockInfo(2).bits(), 32);
  EXPECT_TRUE(full.blockInfo(2).forPacked());
  EXPECT_GT(full.blockInfo(3).gcd, 1u);
  EXPECT_TRUE(full.blockInfo(3).linearFit());
  EXPECT_EQ(0, full.blockInfo(4).bits());
  EXPECT_NE(0, full.blockInfo(4).scaledSlope);
  EXPECT_EQ(3, full.blockInfo(5).bits());
  for (int b = 0; b < 6; ++b) {
    SCOPED_TRACE(b);
    auto count = (uint32_t)full.valuesInBlock(b);
    NumericPointBlock points(full.blockInfo(b), count, bytes.size(), {});
    for (auto [from, to] : {std::pair(0u, count), std::pair(1u, 101u), std::pair(count - 99, count)}) {
      auto window = points.window(from, to);
      points.decode(bytes.subspan(points.payloadOffset() + window.offset, window.bytes), window, [&](auto valueAt) {
        for (uint32_t rank = from; rank < to; ++rank) {
          EXPECT_EQ(values[b * blockSize + rank], valueAt(rank));
        }
      });
    }
    for (uint32_t end = 1; end < 16; ++end) {
      for (uint32_t next = end - 1; next < end + 9; ++next) {
        auto left = points.window(0, end);
        auto right = points.window(next, next + 1);
        EXPECT_EQ(right.offset <= left.offset + left.bytes, points.touches(end, next));
      }
    }
  }
  for (int damage = 0; damage < 3; ++damage) {
    auto info = full.blockInfo(0);
    if (damage == 0) info.setPayload(info.payloadOffset(), 63);
    if (damage == 1) info.setPayload(bytes.size() - 8, 64); // First scalar fits, whole block does not.
    if (damage == 2) info.gcd = 0;
    EXPECT_THROW(NumericPointBlock(info, blockSize, bytes.size(), {}), SegmentCorruptError);
  }
}

TEST_F(IntColTest, CheckedMonotonicEndpointWindows) {
  constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;
  RAMDir dir;
  auto file = dir.createFile("endpoints");
  OutputStream out(file.get());
  MemPool pool;
  MonoWriter writer(pool, out);
  std::vector<int64_t> ends;
  int64_t value = 0;
  for (uint32_t i = 0; i < 2 * blockSize + 9; ++i) {
    value += i < blockSize ? 1 : i == 2 * blockSize + 1 ? 1LL << 60 : 1 + i % 3;
    ends.push_back(value);
    writer.addInt64(value);
  }
  auto encoded = writer.finish();
  out.close();
  dir.finishFile(*file);
  auto in = dir.openFile("endpoints");
  OperationReadScope hold;
  auto image = hold.scope.pin(ReadPart(*in, 0, in->size(), PartKind::CONTROL).whole());
  auto bytes = image.subspan(encoded.columnLoc, encoded.columnMetaOff + encoded.indexBytes);
  using Points = MonotonicPoints<uint32_t>;
  Points points({seg_location(0, encoded.columnLoc), bytes.size()}, (uint32_t)ends.size(), {});
  MonoReader whole(bytes, ends.size(), {});
  auto table = points.table(bytes.last(points.descriptors().bytes));
  ASSERT_EQ(0, table[0].bits());
  ASSERT_TRUE(table[1].forPacked());
  ASSERT_GT(table[1].bits(), 0);
  ASSERT_EQ(NumBlockInfo::RAW_BITS, table[2].bits());

  std::array<uint32_t, 6> selected = {0, blockSize - 1, blockSize, blockSize, blockSize + 9, 2 * blockSize + 2};
  std::vector<uint32_t> ranks;
  points.endpointRanks(selected.size(), [&](size_t i) { return selected[i]; },
                       [&](uint32_t rank) { ranks.push_back(rank); });
  EXPECT_EQ((std::vector<uint32_t>{0, blockSize - 2, blockSize - 1, blockSize, blockSize + 8,
                                  blockSize + 9, 2 * blockSize + 1, 2 * blockSize + 2, 2 * blockSize + 8}), ranks);
  Points::Check check(points, ends.back(), Points::Increment::ONE);
  points.walk(ranks, [&](uint32_t index) -> const auto& { return table[index]; },
      [&](uint32_t index, const NumBlockInfo& info, auto window, size_t first, size_t end) {
    if (index == 0) { EXPECT_EQ(0u, window.bytes); }
    if (index == 2 && end - first == 2) { EXPECT_EQ(16u, window.bytes); }
    auto block = points.block(index, info);
    block.decode(bytes.subspan(block.payloadOffset() + window.offset, window.bytes), window, [&](auto decode) {
      for (size_t i = first; i < end; ++i) {
        auto rank = ranks[i];
        auto actual = decode(rank % blockSize);
        EXPECT_EQ(ends[rank], actual);
        EXPECT_EQ(whole.valueAt(rank), actual);
        check.observe(rank, actual);
      }
    });
    return true;
  });
  check.finish();

  auto damaged = table[2];
  damaged.gcd = 2;
  EXPECT_THROW(points.block(2, damaged), SegmentCorruptError);
  damaged = table[2];
  damaged.setPayload(points.payload().bytes - 8, NumBlockInfo::RAW_BITS);
  EXPECT_THROW(points.block(2, damaged), SegmentCorruptError);
  Points::Check gap(points, ends.back(), Points::Increment::ONE);
  gap.observe(0, 1);
  EXPECT_THROW(gap.observe(blockSize, blockSize), SegmentCorruptError);
  EXPECT_THROW(gap.observe(ends.size() - 1, ends.back() - 1), SegmentCorruptError);
}

TEST_F(IntColTest, MonotonicOffsetsAllowEqualEndsAndWideRanks) {
  using Points = MonotonicPoints<uint64_t>;
  constexpr uint64_t rank = (1ULL << 45) + 1;
  constexpr int64_t count = (int64_t)rank + 2;
  constexpr auto blockSize = NumColumnFormat::BLOCK_SIZE;
  Points points({seg_location(0, 0), NumColumnFormat::descriptorBytes(count)}, (uint64_t)count, {});
  NumBlockInfo info;
  std::vector<uint64_t> ranks;
  points.endpointRanks(1, [](size_t) { return rank; }, [&](uint64_t end) { ranks.push_back(end); });
  EXPECT_EQ((std::vector<uint64_t>{rank - 1, rank, rank + 1}), ranks);
  Points::Check zero(points, 0, Points::Increment::ZERO);
  points.walk(ranks, [&](uint64_t index) -> const NumBlockInfo& {
    EXPECT_EQ(rank / blockSize, index);
    EXPECT_EQ(index * sizeof(info), points.descriptorOffset(index));
    EXPECT_GT(points.descriptorOffset(index), 1ULL << 32);
    return info;
  }, [&](uint64_t, const NumBlockInfo& descriptor, LinearPack::Window window, size_t first, size_t end) {
    EXPECT_EQ(0u, window.bytes);
    NumericPointBlock::decode(descriptor, {}, window, [&](auto select) {
      for (size_t i = first; i < end; ++i) zero.observe(ranks[i], select((uint32_t)(ranks[i] % blockSize)));
    });
    return true;
  });
  zero.finish();
  Points::Check equal(points, 7, Points::Increment::ZERO);
  equal.observe(rank - 1, 7);
  equal.observe(rank, 7);
  EXPECT_THROW(equal.observe(rank + 1, 6), SegmentCorruptError);
  equal.observe(rank + 1, 7);
  equal.finish();
  Points::Check shortEnd(points, 7, Points::Increment::ZERO);
  EXPECT_THROW(shortEnd.observe(rank + 1, 6), SegmentCorruptError);
}

TEST_F(IntColTest, MonotonicWindowCrossesWideBlockBoundary) {
  using Points = MonotonicPoints<uint64_t>;
  constexpr uint64_t boundary = 1ULL << 45;
  constexpr uint64_t block = boundary / NumColumnFormat::BLOCK_SIZE;
  constexpr uint64_t firstBytes = NumColumnFormat::BLOCK_SIZE * sizeof(int64_t);
  constexpr int64_t count = (int64_t)boundary + 3;
  uint64_t bytes = NumColumnFormat::indexOffset(firstBytes + 3 * sizeof(int64_t));
  Points points({seg_location(0, 0), bytes + NumColumnFormat::descriptorBytes(count)}, (uint64_t)count, {});
  const std::array ranks{boundary - 1, boundary, boundary + 1, boundary + 2};
  const std::array<int64_t, 4> values{5, 8, 9, 12};
  NumBlockInfo left;
  left.setPayload(0, NumBlockInfo::RAW_BITS);
  NumBlockInfo right;
  right.setPayload(firstBytes, NumBlockInfo::RAW_BITS);
  int binds = 0;
  int windows = 0;
  Points::Check check(points, values.back(), Points::Increment::ZERO);
  points.walk(ranks, [&](uint64_t index) -> const NumBlockInfo& {
    EXPECT_EQ(block - 1 + binds++, index);
    EXPECT_EQ(index * sizeof(NumBlockInfo), points.descriptorOffset(index));
    EXPECT_GT(index, 1ULL << 32);
    return index == block - 1 ? left : right;
  }, [&](uint64_t index, const NumBlockInfo& descriptor, LinearPack::Window window, size_t first, size_t past) {
    ++windows;
    bool tail = index == block;
    EXPECT_EQ(tail ? 0 : firstBytes - sizeof(int64_t), window.offset);
    EXPECT_EQ(tail ? 3 : 1, past - first);
    EXPECT_EQ((past - first) * sizeof(int64_t), window.bytes);
    auto raw = std::span(values).subspan(first, past - first);
    NumericPointBlock::decode(descriptor, ReadView((const char*)raw.data(), raw.size_bytes()), window,
        [&](auto select) {
      for (size_t i = first; i < past; ++i) {
        auto actual = select((uint32_t)(ranks[i] % NumColumnFormat::BLOCK_SIZE));
        EXPECT_EQ(values[i], actual);
        check.observe(ranks[i], actual);
      }
    });
    return true;
  });
  check.finish();
  EXPECT_EQ(2, binds);
  EXPECT_EQ(2, windows);
  EXPECT_THROW(points.block(block + 1, right), SegmentCorruptError);
}

TEST_F(IntColTest, NumericPointWindowAboveUint32Ranks) {
  uint64_t rank = (1ULL << 32) + 3 * NumColumnFormat::BLOCK_SIZE + 1;
  auto base = NumericPointBlock::blockBase(rank);
  ASSERT_EQ(rank - 1, base);
  NumBlockInfo info;
  info.setPayload(0, NumBlockInfo::RAW_BITS);
  std::array<int64_t, 3> values = {-7, 42, 17};
  NumericPointBlock block(info, values.size(), sizeof(values), {});
  auto window = block.window((uint32_t)(rank - base), (uint32_t)(rank - base + 2));
  auto bytes = ReadView((const char*)values.data(), sizeof(values)).subspan(window.offset, window.bytes);
  block.decode(bytes, window, [&](auto read) {
    EXPECT_EQ(42, read((uint32_t)(rank - base)));
    EXPECT_EQ(17, read((uint32_t)(rank + 1 - base)));
  });
}

TEST_F(IntColTest, NumericPointWindowGuard) {
#if defined(__unix__) || defined(__APPLE__)
  auto page = (size_t)sysconf(_SC_PAGESIZE);
  void* mapping = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  auto unmap = scope_guard([&] { munmap(mapping, 2 * page); });
  auto* guard = (char*)mapping + page;
  ASSERT_EQ(0, mprotect(guard, page, PROT_NONE));

  constexpr uint32_t count = 301;
  for (uint8_t bits : {(uint8_t)3, (uint8_t)55}) {
    std::vector<char> payload;
    LinearPack::Writer pack(payload, bits);
    SplitMix64 rng(42);
    std::array<uint64_t, count> expected;
    for (auto& value : expected) {
      value = rng() & LinearPack::mask64(bits);
      pack.append(value);
    }
    pack.finish();
    NumBlockInfo info;
    info.setPayload(0, bits);
    NumericPointBlock block(info, count, payload.size(), {});
    for (auto [first, end] : {std::pair(1u, 101u), std::pair(count - 99, count)}) {
      auto window = block.window(first, end);
      ASSERT_LE(window.bytes + kReadViewSlack, page);
      auto* data = guard - kReadViewSlack - window.bytes;
      std::memcpy(data, payload.data() + window.offset, window.bytes);
      block.decode(ReadView(data, window.bytes), window, [&](auto valueAt) {
        for (uint32_t rank = first; rank < end; ++rank) EXPECT_EQ(expected[rank], (uint64_t)valueAt(rank));
      });
    }
  }
#else
  GTEST_SKIP() << "guard-page allocation requires mmap";
#endif
}

TEST_F(IntColTest, linearPackFormatCorners) {
  auto check = [](std::span<const int64_t> expected) {
    RAMDir dir;
    auto file = dir.createFile("numeric");
    OutputStream out(file.get());
    out.writeStr("odd");
    IntColWriter writer(out, true);
    for (int64_t value : expected) writer.addInt64(value);
    auto data = writer.finish();
    out.close();
    dir.finishFile(*file);

    auto in = dir.openFile("numeric");
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
    InputStream input = InputStream(hold.data(), hold.data() + hold.size());
    IntColReader reader(std::span(input.ptr(data.columnLoc), data.blocksBytes),
                        std::span(input.ptr(data.columnLoc + data.columnMetaOff), data.indexBytes),
                        data.numValues);
    EXPECT_EQ(reader.numValues(), (int64_t)expected.size());
    EXPECT_EQ(reader.numBlocks(),
              ((int64_t)expected.size() + IntColReader::BLOCK_SIZE - 1) /
                  IntColReader::BLOCK_SIZE);

    IntColReader::SparseValues sparse(reader);
    IntColReader::BulkValues bulk(reader);
    for (int64_t i = 0; i < (int64_t)expected.size(); i++) {
      EXPECT_EQ(sparse.valueAt(i), expected[(size_t)i]) << "rank=" << i;
      EXPECT_EQ(bulk.valueAt(i), expected[(size_t)i]) << "rank=" << i;
    }
    for (int64_t block = 0; block < reader.numBlocks(); block++) {
      int64_t start = block * IntColReader::BLOCK_SIZE;
      int64_t end = std::min<int64_t>(
          start + IntColReader::BLOCK_SIZE, expected.size());
      auto [minIt, maxIt] = std::minmax_element(
          expected.begin() + start, expected.begin() + end);
      NumBlockZone zone = reader.blockZone(block);
      EXPECT_EQ(zone.min, *minIt);
      EXPECT_EQ(zone.max, *maxIt);
    }
    constexpr int64_t kLeaf = NumColumnFormat::LEAF_ZONE_SIZE;
    EXPECT_EQ(reader.numLeafZones(),
              ((int64_t)expected.size() + kLeaf - 1) / kLeaf);
    for (int64_t leaf = 0; leaf < reader.numLeafZones(); leaf++) {
      int64_t start = leaf * kLeaf;
      int64_t end = std::min<int64_t>(start + kLeaf, expected.size());
      auto [minIt, maxIt] = std::minmax_element(
          expected.begin() + start, expected.begin() + end);
      NumBlockZone zone = reader.leafMeta().leafZone(leaf);
      EXPECT_EQ(zone.min, *minIt) << "leaf=" << leaf;
      EXPECT_EQ(zone.max, *maxIt) << "leaf=" << leaf;
    }
    expectLeafVisitOrders(reader);
    expectValueSketch(reader, expected);
    auto [minIt, maxIt] = std::minmax_element(expected.begin(), expected.end());
    EXPECT_EQ((field_parts::ScalarBounds{*minIt, *maxIt}), data.bounds);
    return reader.blockInfo(0);
  };

  auto bits0 = check(std::array<int64_t, 1>{42});
  EXPECT_EQ(bits0.bits(), 0);
  EXPECT_EQ(bits0.scaledSlope, 0);

  auto flatWidth = [&](uint8_t bits) {
    int64_t max = (int64_t)((1ULL << bits) - 1);
    return check(std::array<int64_t, 5>{0, max, 1, max, 0});
  };
  EXPECT_EQ(flatWidth(1).bits(), 1);
  EXPECT_EQ(flatWidth(32).bits(), 32);
  EXPECT_EQ(flatWidth(33).bits(), 33);
  EXPECT_EQ(flatWidth(57).bits(), 57);

  auto raw = check(std::array<int64_t, 5>{
      0, (int64_t)(1ULL << 58), 1, (int64_t)(1ULL << 58), 0});
  EXPECT_EQ(raw.bits(), NumColumnFormat::RAW_BITS);

  auto gcd = check(std::array<int64_t, 5>{100, 190, 130, 160, 100});
  EXPECT_EQ(gcd.gcd, 30);
  EXPECT_EQ(gcd.scaledSlope, 0);

  std::array<int64_t, 257> rising;
  std::array<int64_t, 257> falling;
  for (int64_t i = 0; i < (int64_t)rising.size(); i++) {
    rising[(size_t)i] = 1000 + i * 17 + (i == 128 ? 3 : 0);
    falling[(size_t)i] = 1000 + ((int64_t)falling.size() - 1 - i) * 17
        + (i == 128 ? 3 : 0);
  }
  EXPECT_GT(check(rising).scaledSlope, 0);
  EXPECT_LT(check(falling).scaledSlope, 0);

  std::vector<int64_t> tail(IntColReader::BLOCK_SIZE + 17);
  for (int64_t i = 0; i < (int64_t)tail.size(); i++) {
    tail[(size_t)i] = i * 5 + i % 7;
  }
  check(tail);

  auto extremes = check(std::array<int64_t, 2>{
      std::numeric_limits<int64_t>::min(),
      std::numeric_limits<int64_t>::max()});
  EXPECT_EQ(extremes.gcd, std::numeric_limits<uint64_t>::max());

  auto wrapping = check(std::array<int64_t, 4>{
      std::numeric_limits<int64_t>::min(),
      std::numeric_limits<int64_t>::min(),
      std::numeric_limits<int64_t>::min() + 2,
      std::numeric_limits<int64_t>::min() + 3});
  EXPECT_EQ(wrapping.gcd, 1);
  EXPECT_EQ(wrapping.baseBits,
            (uint64_t)std::numeric_limits<int64_t>::max());

  // Counts hugging every leaf/frame/block boundary: the leaf-zone oracle in
  // check() proves the partial-leaf and partial-block geometry.
  std::vector<int64_t> ramp;
  for (int64_t count : {1, 127, 128, 511, 512, 513, 4095, 4096, 4097,
                        3 * 4096 + 700}) {
    ramp.resize((size_t)count);
    for (int64_t i = 0; i < count; i++) {
      ramp[(size_t)i] =
          (int64_t)(((uint64_t)i * 2654435761u) % 100000) - 50000;
    }
    check(ramp);
  }
}

// One column of `values` written with `codecs`, read back through every read
// path (sparse and bulk, point reads backwards off frame starts) with its
// zones checked. Returns the column's bytes: payload, alignment and block
// descriptors, the zones and the rest of the metadata excluded.
struct CodecColumn {
  RAMDir dir;
  std::shared_ptr<InputFile> in;
  OperationReadScope holdReads;
  std::optional<InputStream> input;
  std::optional<IntColReader> reader;
  int64_t blockBytes = 0;

  CodecColumn(std::span<const int64_t> values, NumColumnFormat::BlockCodecs codecs) {
    auto out = dir.createFile("numeric");
    OutputStream stream(out.get());
    IntColWriter writer(stream, false, false, codecs);
    for (int64_t value : values) writer.addInt64(value);
    auto data = writer.finish();
    stream.close();
    dir.finishFile(*out);
    in = dir.openFile("numeric");
    auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
    input.emplace(hold.data(), hold.data() + hold.size());
    blocks = std::span(input->ptr(data.columnLoc), data.blocksBytes);
    index = std::span(input->ptr(data.columnLoc + data.columnMetaOff), data.indexBytes);
    reader.emplace(blocks, index, data.numValues);
    int64_t blocks = reader->numBlocks();
    blockBytes = data.columnMetaOff + blocks * (int64_t)sizeof(NumBlockInfo);
    fileBytes.assign(hold.data(), hold.data() + hold.size());
  }

  std::vector<char> fileBytes;
  std::span<const char> blocks;
  std::span<const char> index;

  void expectValues(std::span<const int64_t> values) {
    IntColReader::SparseValues sparse(*reader);
    IntColReader::BulkValues bulk(*reader);
    for (int64_t i = 0; i < (int64_t)values.size(); i++) {
      ASSERT_EQ(sparse.valueAt(i), values[(size_t)i]) << "rank=" << i;
      ASSERT_EQ(bulk.valueAt(i), values[(size_t)i]) << "rank=" << i;
    }
    // Point reads backwards, off frame starts.
    IntColReader::SparseValues backwards(*reader);
    for (int64_t i = (int64_t)values.size() - 1; i >= 0; i -= 37) {
      ASSERT_EQ(backwards.valueAt(i), values[(size_t)i]) << "rank=" << i;
    }
    for (int64_t block = 0; block < reader->numBlocks(); block++) {
      int64_t start = block * IntColReader::BLOCK_SIZE;
      int64_t end = start + reader->valuesInBlock(block);
      auto [minIt, maxIt] = std::minmax_element(values.begin() + start,
                                                values.begin() + end);
      EXPECT_EQ(reader->blockZone(block).min, *minIt);
      EXPECT_EQ(reader->blockZone(block).max, *maxIt);
      // A walk's per-block point reader, where it covers the block.
      NumBlockPointReader point;
      if (!point.open(reader->valueColumn(), block)) continue;
      for (int64_t i = start; i < end; i += 3) {
        ASSERT_EQ(point.valueAt((uint32_t)(i - start)), values[(size_t)i]) << "rank=" << i;
      }
    }
  }

  // The kinds of the column's blocks, or of its whole blocks only: a tail of
  // a few hundred values may lack the gaps or outliers that pay for a kind.
  std::vector<NumBlockKind> kinds(bool wholeOnly = false) const {
    std::vector<NumBlockKind> kinds;
    for (int64_t block = 0; block < reader->numBlocks(); block++) {
      if (wholeOnly && reader->valuesInBlock(block) < (int32_t)IntColReader::BLOCK_SIZE) continue;
      kinds.push_back(reader->blockInfo(block).kind());
    }
    return kinds;
  }
};

static NumColumnFormat::BlockCodecs codecsFor(NumColumnFormat::ValueDomain domain) {
  return {.enabled = true, .domain = domain};
}

// Each block kind is chosen on the data shape it targets, only when it is
// smaller than FOR, and decodes back to the stored values; with the codecs
// off (internal columns) every block stays FOR. The last block is a partial
// one, above the 128-value floor for the other kinds.
TEST_F(IntColTest, codecBlockKinds) {
  constexpr size_t N = 3 * IntColReader::BLOCK_SIZE + 300;
  for (auto& corpus : numericCorpora(N)) {
    SCOPED_TRACE(corpus.name);
    CodecColumn on(corpus.values, codecsFor(corpus.domain));
    on.expectValues(corpus.values);
    for (NumBlockKind kind : on.kinds(true)) EXPECT_EQ((int)corpus.kind, (int)kind);
    // The choice is a function of the values: a second write is the same.
    EXPECT_EQ(on.fileBytes, CodecColumn(corpus.values, codecsFor(corpus.domain)).fileBytes);
    CodecColumn off(corpus.values, {});
    off.expectValues(corpus.values);
    for (NumBlockKind kind : off.kinds()) EXPECT_EQ((int)NumBlockKind::FOR, (int)kind);
    EXPECT_LE(on.blockBytes, off.blockBytes);
    // Sizes per corpus for the record (--gtest_output=xml).
    RecordProperty(std::string(corpus.name), std::format(
        "{:.2f} -> {:.2f} bits/value",
        8.0 * (double)off.blockBytes / (double)N, 8.0 * (double)on.blockBytes / (double)N));
  }

  // The same bits as an INT column are never read as doubles.
  auto doubles = numericCorpora(N)[0].values;
  CodecColumn asInt(doubles, codecsFor(NumColumnFormat::ValueDomain::INT));
  asInt.expectValues(doubles);
  for (NumBlockKind kind : asInt.kinds()) {
    EXPECT_NE((int)NumBlockKind::ALP_DOUBLE, (int)kind);
  }

  // Short columns keep the plain layout: the other kinds need a whole frame.
  std::vector<int64_t> few(100, 404);
  few[7] = 200;
  CodecColumn small(few, codecsFor(NumColumnFormat::ValueDomain::INT));
  small.expectValues(few);
  EXPECT_EQ((int)NumBlockKind::FOR, (int)small.kinds()[0]);
}

// Windowed point reads (retrieval) over every block kind. A window holds
// only the bytes NumericPointBlock::window names (each is decoded from its
// own copy), and a window of another kind than FOR spans what its point
// reads need beyond their slots. A descriptor of an unknown kind is corrupt.
TEST_F(IntColTest, codecPointBlocks) {
  constexpr uint32_t blockSize = IntColReader::BLOCK_SIZE;
  constexpr size_t N = 2 * blockSize + 300;
  for (auto& corpus : numericCorpora(N)) {
    SCOPED_TRACE(corpus.name);
    CodecColumn on(corpus.values, codecsFor(corpus.domain));
    const NumColumn& column = on.reader->valueColumn();
    for (int64_t b = 0; b < column.numBlocks(); b++) {
      const auto& info = column.blockInfo(b);
      auto count = (uint32_t)column.valuesInBlock(b);
      size_t blockBytes = encodedNumericBlockBytes(info, count);
      NumericPointBlock points(info, count, column.payloadBytes(), {});
      auto read = [&](uint32_t from, uint32_t to) {
        auto window = points.window(from, to);
        EXPECT_LE(window.offset + window.bytes, blockBytes);
        std::vector<char> copy(window.bytes + kReadViewSlack);
        memcpy(copy.data(), column.blockPayload(b) + window.offset, window.bytes);
        points.decode(ReadView(copy.data(), window.bytes), window, [&](auto valueAt) {
          for (uint32_t rank = from; rank < to; ++rank) {
            ASSERT_EQ(corpus.values[(size_t)b * blockSize + rank], valueAt(rank)) << "rank=" << rank;
          }
        });
        return window;
      };
      read(0, count);
      auto low = read(1, 101);
      auto high = read(count - 99, count);
      auto one = read(count / 2, count / 2 + 1);
      if (info.forPacked() || info.raw()) continue;
      bool slotsAlone = info.patched() && info.exceptions() == 0;
      // Every rank of a block joins one window unless its slots read alone.
      EXPECT_EQ(!slotsAlone || info.bits() == 0, points.touches(1, count - 1));
      switch (info.kind()) {
      case NumBlockKind::DICT:
        // The dictionary and the codes before the window's end.
        EXPECT_EQ(0u, low.offset);
        EXPECT_EQ(info.dictSize() * sizeof(int64_t) + LinearPack::packedByteSize(101, info.bits()), low.bytes);
        EXPECT_EQ(blockBytes, high.bytes);
        EXPECT_TRUE(points.narrows(low, high));
        EXPECT_FALSE(points.narrows(high, high));
        break;
      case NumBlockKind::RUNS:
        EXPECT_EQ(blockBytes, one.bytes);
        EXPECT_FALSE(points.narrows(one, low));
        break;
      default:
        if (slotsAlone) {
          EXPECT_EQ(LinearPack::window(count, count / 2, count / 2 + 1, info.bits()).bytes, one.bytes);
          EXPECT_TRUE(points.narrows(one, one));
        } else {
          // The slots, then on through the exceptions that end the block.
          EXPECT_EQ(blockBytes, low.offset + low.bytes);
          EXPECT_LT(high.bytes, low.bytes);
          EXPECT_FALSE(points.narrows(low, low));
        }
        break;
      }
      auto damaged = info;
      damaged.offsetAndBits |= 0xFULL << NumBlockInfo::KIND_SHIFT;
      EXPECT_THROW(NumericPointBlock(damaged, count, column.payloadBytes(), {}), SegmentCorruptError);
    }
  }
}

// A payload no writer produces is rejected where a reader checks what it
// reads (windowed point reads, the encoded block a merge copies or decodes),
// and the unchecked decodes stay inside the block and their output: run ends
// out of order, a frame entry past the runs, exception ranks out of order or
// past the block, a dictionary code past its dictionary.
TEST_F(IntColTest, codecDamagedPayloads) {
  constexpr uint32_t blockSize = IntColReader::BLOCK_SIZE;
  constexpr uint32_t frameSize = NumColumnFormat::BULK_SIZE;
  constexpr size_t N = blockSize;
  auto corpora = numericCorpora(N);
  auto corpus = [&](std::string_view name) -> const NumericCorpus& {
    return *std::ranges::find(corpora, name, &NumericCorpus::name);
  };
  // Three codes take 2 bits, so a code can name a fourth entry.
  std::vector<int64_t> three(N);
  for (size_t i = 0; i < N; i++) three[i] = std::array<int64_t, 3>{200, 301, 404}[i * 7919 % 3];

  auto u16At = [](std::vector<char>& bytes, size_t at) { return (uint16_t*)(bytes.data() + at); };
  struct Damage {
    std::string_view name;
    std::span<const int64_t> values;
    NumBlockKind kind;
    // Damages the block's payload, returning a rank whose point read must fail.
    std::function<uint32_t(const NumBlockInfo&, std::vector<char>&)> apply;
  };
  auto exceptionRanks = [](const NumBlockInfo& info) {
    return (size_t)LinearPack::packedByteSize(blockSize, info.bits());
  };
  std::vector<Damage> damages{
    {"run ends out of order", corpus("clustered_codes").values, NumBlockKind::RUNS,
     [&](const NumBlockInfo&, std::vector<char>& bytes) {
       size_t ends = BlockRuns::frames(blockSize) * sizeof(uint16_t);
       std::swap(*u16At(bytes, ends), *u16At(bytes, ends + 2));
       return 0u;
     }},
    {"last run end short of the block", corpus("clustered_codes").values, NumBlockKind::RUNS,
     [&](const NumBlockInfo& info, std::vector<char>& bytes) {
       size_t ends = BlockRuns::frames(blockSize) * sizeof(uint16_t);
       *u16At(bytes, ends + (info.runCount() - 1) * sizeof(uint16_t)) = blockSize - 1;
       return blockSize - 1;
     }},
    {"run ends all zero", corpus("clustered_ints").values, NumBlockKind::RUNS,
     [&](const NumBlockInfo& info, std::vector<char>& bytes) {
       size_t ends = BlockRuns::frames(blockSize) * sizeof(uint16_t);
       std::fill_n(bytes.begin() + (ptrdiff_t)ends, info.runCount() * sizeof(uint16_t), 0);
       return 5u;
     }},
    {"frame entry past the runs", corpus("clustered_ints").values, NumBlockKind::RUNS,
     [&](const NumBlockInfo&, std::vector<char>& bytes) {
       for (uint32_t frame = 0; frame < BlockRuns::frames(blockSize); frame++) {
         *u16At(bytes, frame * sizeof(uint16_t)) = UINT16_MAX;
       }
       return 300u;
     }},
    {"exception ranks out of order", corpus("outliers").values, NumBlockKind::FOR_PATCHED,
     [&](const NumBlockInfo& info, std::vector<char>& bytes) {
       size_t ranks = exceptionRanks(info);
       std::swap(*u16At(bytes, ranks), *u16At(bytes, ranks + 2));
       return 0u;
     }},
    {"exception ranks past the block", corpus("outliers").values, NumBlockKind::FOR_PATCHED,
     [&](const NumBlockInfo& info, std::vector<char>& bytes) {
       size_t ranks = exceptionRanks(info);
       uint64_t exceptions = info.exceptions();
       for (uint64_t x = 0; x < exceptions; x++) {
         *u16At(bytes, ranks + x * 2) = (uint16_t)(UINT16_MAX - (exceptions - 1 - x));
       }
       return 0u;
     }},
    {"exception ranks below the frame", corpus("signed_doubles").values, NumBlockKind::ALP_DOUBLE,
     [&](const NumBlockInfo& info, std::vector<char>& bytes) {
       // Rank 0 follows the first exception of a later frame: a frame
       // decode that indexed its output by it would write before the frame.
       size_t ranks = exceptionRanks(info);
       uint64_t later = 0;
       while (later < info.exceptions() && *u16At(bytes, ranks + later * 2) < 3 * frameSize) later++;
       EXPECT_LT(later + 1, info.exceptions());
       *u16At(bytes, ranks + (later + 1) * 2) = 0;
       return 0u;
     }},
    {"dictionary code past the dictionary", three, NumBlockKind::DICT,
     [&](const NumBlockInfo& info, std::vector<char>& bytes) {
       EXPECT_EQ(3u, info.dictSize());
       EXPECT_EQ(2, info.bits());
       // Rank 5 of the 2-bit codes: bits 10 and 11.
       bytes[info.dictSize() * sizeof(int64_t) + 1] |= 0x0c;
       return 5u;
     }},
  };
  for (auto& damage : damages) {
    SCOPED_TRACE(damage.name);
    NumColumnFormat::ValueDomain domain = damage.kind == NumBlockKind::ALP_DOUBLE
        ? NumColumnFormat::ValueDomain::DOUBLE : NumColumnFormat::ValueDomain::INT;
    CodecColumn on(damage.values, codecsFor(domain));
    NumBlockInfo info = on.reader->blockInfo(0);
    ASSERT_EQ((int)damage.kind, (int)info.kind());
    size_t blockBytes = encodedNumericBlockBytes(info, blockSize);
    // The column's only block: its payload, then slack as a view has.
    std::vector<char> payload(on.blocks.begin(), on.blocks.end());
    payload.resize(payload.size() + LinearPack::TAIL_PAD + kReadViewSlack);
    uint32_t failing = damage.apply(info, payload);

    NumericPointBlock points(info, blockSize, blockBytes, {});
    auto window = points.window(failing, failing + 1);
    EXPECT_THROW(points.decode(ReadView(payload.data() + window.offset, window.bytes), window,
                               [&](auto valueAt) { valueAt(failing); }),
                 SegmentCorruptError);
    IntColReader damaged(std::span<const char>(payload.data(), on.blocks.size()), on.index, (int64_t)N);
    if (damage.kind == NumBlockKind::DICT) {
      // Codes are one per value: the encoded block is not walked for them.
      EXPECT_NO_THROW(damaged.encodedBlock(0));
    } else {
      EXPECT_THROW(damaged.encodedBlock(0), SegmentCorruptError);
    }

    // Unchecked decodes: every frame writes its own values only, and every
    // point read returns.
    const NumColumn& column = damaged.valueColumn();
    constexpr int64_t GUARD = 0x5a5a5a5a5a5a5a5a;
    for (int64_t start = 0; start < (int64_t)N; start += frameSize) {
      std::array<int64_t, 3 * frameSize> out;
      out.fill(GUARD);
      uint32_t count = 0;
      ASSERT_EQ(start, column.decodeFrame(start, out.data() + frameSize, count));
      ASSERT_EQ(frameSize, count);
      for (uint32_t i = 0; i < frameSize; i++) {
        ASSERT_EQ(GUARD, out[i]) << "frame " << start;
        ASSERT_EQ(GUARD, out[2 * frameSize + i]) << "frame " << start;
      }
    }
    int64_t sum = 0;
    NumBlockPointReader pointReader;
    bool opened = pointReader.open(column, 0);
    for (int64_t rank = 0; rank < (int64_t)N; rank++) {
      sum += column.valueAt(rank);
      if (opened) sum += pointReader.valueAt((uint32_t)rank);
    }
    if (info.runShaped()) {
      int64_t at = 0;
      column.forEachRun(0, (int64_t)N, [&](int64_t from, int64_t to, int64_t value) {
        EXPECT_EQ(at, from);
        EXPECT_LT(from, to);
        at = to;
        sum += value;
      });
      EXPECT_EQ((int64_t)N, at);
    }
    volatile int64_t read = sum;
    unused(read);
  }
}

// Kind edge cases: outliers at both ends of a FOR_PATCHED block,
// a RAW-wide block narrowed by patching, exception-heavy ALP blocks, and
// floats stored out of int32 range (never ALP-scaled).
TEST_F(IntColTest, codecKindCorners) {
  constexpr size_t N = 2 * IntColReader::BLOCK_SIZE + 129;
  std::mt19937_64 gen(5);
  std::vector<int64_t> values(N);
  auto expectKind = [&](NumColumnFormat::ValueDomain domain, NumBlockKind kind) {
    CodecColumn column(values, codecsFor(domain));
    column.expectValues(values);
    for (NumBlockKind k : column.kinds(true)) EXPECT_EQ((int)kind, (int)k);
  };
  using Domain = NumColumnFormat::ValueDomain;

  for (size_t i = 0; i < N; i++) {
    values[i] = (int64_t)(gen() % 100);
    if (i % 997 == 3) values[i] = std::numeric_limits<int64_t>::min() + (int64_t)i;
    if (i % 991 == 5) values[i] = std::numeric_limits<int64_t>::max() - (int64_t)i;
  }
  values.back() = std::numeric_limits<int64_t>::min();  // the tail block patches too
  expectKind(Domain::INT, NumBlockKind::FOR_PATCHED);
  {
    CodecColumn column(values, codecsFor(Domain::INT));
    EXPECT_EQ((int)NumBlockKind::FOR_PATCHED, (int)column.kinds().back());
  }

  // Mostly irrational: ALP pays for its exceptions and loses to RAW FOR,
  // or patches what it cannot scale.
  for (size_t i = 0; i < N; i++) {
    double v = i % 3 == 0 ? std::sqrt((double)i + 0.5) : (double)(gen() % 1000) / 4.0;
    values[i] = doubleToSortableInt64(v);
  }
  {
    CodecColumn column(values, codecsFor(Domain::DOUBLE));
    column.expectValues(values);
  }

  // Runs across frame and block bounds, of values too wide to pack (the
  // int64 extremes), then of narrow negative values, and doubles of both
  // signs with NaN: RUNS with plain or packed run values.
  for (size_t i = 0; i < N; i++) {
    constexpr int64_t WIDE[] = {std::numeric_limits<int64_t>::min(), -1, 0,
                                std::numeric_limits<int64_t>::max()};
    values[i] = WIDE[(i / 97) % 4];
  }
  expectKind(Domain::INT, NumBlockKind::RUNS);
  for (size_t i = 0; i < N; i++) values[i] = -(int64_t)((i / 61) % 13) * 7 - 1000;
  expectKind(Domain::INT, NumBlockKind::RUNS);
  for (size_t i = 0; i < N; i++) {
    double v = (i / 50) % 5 == 4 ? std::numeric_limits<double>::quiet_NaN()
                                 : (double)((int64_t)((i / 50) % 5) - 2) * 1.25;
    values[i] = doubleToSortableInt64(v);
  }
  expectKind(Domain::DOUBLE, NumBlockKind::RUNS);
  // Runs averaging under RUNS_MIN_LENGTH stay with another kind.
  for (size_t i = 0; i < N; i++) values[i] = (int64_t)((i / 4) % 3);
  {
    CodecColumn column(values, codecsFor(Domain::INT));
    column.expectValues(values);
    for (NumBlockKind k : column.kinds()) EXPECT_NE((int)NumBlockKind::RUNS, (int)k);
  }
  // Runs of a flag shorter than a frame: FOR packs it in a bit a value and
  // point-reads it faster, so the runs cannot save their minimum. Runs of a
  // frame or more need only be smaller.
  for (size_t i = 0; i < N; i++) values[i] = (int64_t)((i / 400) % 2);
  expectKind(Domain::INT, NumBlockKind::RUNS);
  for (size_t i = 0; i < N; i++) values[i] = (int64_t)((i / 50) % 2);
  {
    CodecColumn column(values, codecsFor(Domain::INT));
    column.expectValues(values);
    for (NumBlockKind k : column.kinds()) EXPECT_EQ((int)NumBlockKind::FOR, (int)k);
  }

  // A FLOAT column holding patterns outside int32 decodes them exactly.
  for (size_t i = 0; i < N; i++) {
    values[i] = i % 500 == 1 ? (int64_t)1 << 40
                             : (int64_t)floatToSortableInt32((float)(gen() % 1000) / 2.0f);
  }
  {
    CodecColumn column(values, codecsFor(Domain::FLOAT));
    column.expectValues(values);
  }
}

// Range bounds mapped into each kind's slot domain (NumColumn::slotBounds)
// against the decoded values: off its exceptions, a slot is inside the
// interval exactly when its value is in [lo, hi].
TEST_F(IntColTest, slotBoundsMatchDecodedValues) {
  constexpr size_t N = IntColReader::BLOCK_SIZE + 700;
  constexpr int64_t MIN = std::numeric_limits<int64_t>::min();
  constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
  for (auto& corpus : numericCorpora(N, 11)) {
    SCOPED_TRACE(corpus.name);
    CodecColumn column(corpus.values, codecsFor(corpus.domain));
    IntColReader& reader = *column.reader;
    std::vector<int64_t> sorted = corpus.values;
    std::sort(sorted.begin(), sorted.end());
    std::vector<std::pair<int64_t, int64_t>> ranges = {
        {MIN, MAX}, {MAX, MIN}, {sorted[N / 3], sorted[N / 3 + N / 50]},
        {sorted[N / 2], sorted[N / 2]}, {sorted[N / 2] + 1, sorted[N / 2] + 1},
        {MIN, sorted[N / 10]}, {sorted[N - N / 7], MAX}, {sorted[N - 1], MAX},
        {MIN, sorted[0] - 1}};
    for (int64_t block = 0; block < reader.numBlocks(); block++) {
      int64_t start = block * IntColReader::BLOCK_SIZE;
      const NumBlockInfo info = reader.blockInfo(block);
      for (auto [lo, hi] : ranges) {
        auto bounds = reader.slotBounds(block, lo, hi);
        ASSERT_EQ(info.slotComparable(), bounds.has_value());
        if (!bounds) continue;
        std::vector<bool> exception((size_t)reader.valuesInBlock(block));
        reader.forEachException(start, (uint32_t)exception.size(),
                                [&](int64_t rank, int64_t value) {
          exception[(size_t)(rank - start)] = true;
          EXPECT_EQ(corpus.values[(size_t)rank], value);
        });
        for (int64_t rank = start; rank < start + (int64_t)exception.size();
             rank += NumColumnFormat::BULK_SIZE) {
          uint32_t slots[NumColumnFormat::BULK_SIZE];
          uint32_t count;
          ASSERT_EQ(rank, reader.decodeResidualSubBlock(rank, slots, count));
          for (uint32_t i = 0; i < count; i++) {
            if (exception[(size_t)(rank - start + i)]) continue;
            int64_t value = corpus.values[(size_t)(rank + i)];
            bool inside = bounds->lower <= slots[i] && slots[i] <= bounds->upper;
            ASSERT_EQ(lo <= value && value <= hi, inside)
                << "rank=" << rank + i << " lo=" << lo << " hi=" << hi;
          }
        }
      }
    }
  }
}

// Field sorts and facets over columns whose blocks take the other kinds
// (ALP, RUNS, DICT, FOR_PATCHED), across two segments and after merging
// them, match an oracle over the indexed values.
TEST_F(IntColTest, codecColumnsSortAndFacet) {
  constexpr size_t N = 2 * IntColReader::BLOCK_SIZE + 500;
  auto corpora = numericCorpora(N, 3);
  auto corpus = [&](std::string_view name) -> const NumericCorpus& {
    return *std::ranges::find(corpora, name, &NumericCorpus::name);
  };
  const auto& prices = corpus("prices").values;
  const auto& times = corpus("clustered_ints").values;
  const auto& codes = corpus("status_codes").values;
  const auto& counts = corpus("outliers").values;

  CollectionHelper helper("codec_sort");
  helper.getIndexWriter()->setMergeFactor(100);
  for (size_t half : {0, 1}) {
    std::vector<Doc> docs;
    for (size_t i = half * N / 2; i < (half + 1) * N / 2; i++) {
      docs.push_back(flatdoc("id_s", std::to_string(i),
                             "price_d", sortableInt64ToDouble(prices[i]),
                             "time_i", times[i], "status_i", codes[i],
                             "count_i", counts[i]));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  auto expectKind = [&](std::string_view field, NumBlockKind kind) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    for (auto& segment : reader->segments()) {
      IntColReader column(segment.postingsReader(),
                          *segment.postingsReader().fieldInfo(field));
      EXPECT_EQ((int)kind, (int)column.blockInfo(0).kind()) << field;
    }
  };
  auto check = [&] {
    expectKind("price_d", NumBlockKind::ALP_DOUBLE);
    expectKind("time_i", NumBlockKind::RUNS);
    expectKind("status_i", NumBlockKind::DICT);
    expectKind("count_i", NumBlockKind::FOR_PATCHED);
    for (auto [field, stored] : std::array<std::pair<const char*, const std::vector<int64_t>*>, 4>{{
             {"price_d", &prices}, {"time_i", &times}, {"status_i", &codes},
             {"count_i", &counts}}}) {
      std::vector<int64_t> sorted = *stored;
      std::sort(sorted.begin(), sorted.end());
      for (auto dir : {qb::ASC, qb::DESC}) {
        SCOPED_TRACE(::testing::Message() << field << " desc=" << (dir == qb::DESC));
        auto req = localReq(helper.getSearchEngine());
        req->collection("codec_sort");
        auto& cur = req->topDocs("q").allQuery().fields({"id_s"}).limit(25);
        qb::sort(cur, field, dir);
        req->execute();
        ASSERT_OK(req);
        std::vector<int64_t> got;
        for (auto& doc : req->getDocs()) {
          size_t id = std::stoul(std::get<std::string>(*find(doc, "id_s")));
          got.push_back((*stored)[id]);
        }
        std::vector<int64_t> want(sorted.begin(), sorted.begin() + 25);
        if (dir == qb::DESC) want.assign(sorted.rbegin(), sorted.rbegin() + 25);
        EXPECT_EQ(want, got);
      }
    }
    auto req = localReq(helper.getSearchEngine());
    req->collection("codec_sort").topDocs("q").allQuery().limit(0);
    req->facet("codes", "status_i").limit(-1);
    req->execute();
    ASSERT_OK(req);
    const auto* facet = req->responses[0]->proto.ops.at("codes")->facetResult();
    ASSERT_NE(facet, nullptr);
    auto& ids = std::get<luxir::api::ColInt>(facet->bucket_ids->kind);
    std::map<int64_t, int64_t> want, got;
    for (int64_t code : codes) want[code]++;
    for (size_t b = 0; b < ids.v.size(); b++) got[ids.v[b]] = facet->counts[b];
    EXPECT_EQ(want, got);
  };

  check();
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  ASSERT_EQ(1u, helper.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  check();
}

// Leaf visit orders over ten leaves spanning two blocks (the last one
// partial), with tied mins and tied maxes: ascending by (min, leaf), and
// descending by max with ties by ascending leaf.
TEST_F(IntColTest, leafVisitOrders) {
  constexpr int64_t kLeaf = NumColumnFormat::LEAF_ZONE_SIZE;
  std::vector<NumBlockZone> zones = {{5, 9},  {3, 9}, {5, 7}, {3, 12},
                                     {1, 7},  {5, 12}, {-2, 0}, {8, 8},
                                     {3, 12}, {5, 9}};
  std::vector<int64_t> values;
  for (size_t leaf = 0; leaf < zones.size(); leaf++) {
    int64_t count = leaf + 1 == zones.size() ? 100 : kLeaf;
    auto [min, max] = zones[leaf];
    for (int64_t i = 0; i < count; i++) {
      values.push_back(i == count - 1 ? max : min + i % (max - min + 1));
    }
  }

  RAMDir dir;
  auto file = dir.createFile("numeric");
  OutputStream out(file.get());
  IntColWriter writer(out);
  for (int64_t value : values) writer.addInt64(value);
  auto data = writer.finish();
  out.close();
  dir.finishFile(*file);
  auto in = dir.openFile("numeric");
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
  InputStream input = InputStream(hold.data(), hold.data() + hold.size());
  IntColReader reader(std::span(input.ptr(data.columnLoc), data.blocksBytes),
                      std::span(input.ptr(data.columnLoc + data.columnMetaOff), data.indexBytes),
                      data.numValues);

  ASSERT_EQ((int64_t)zones.size(), reader.numLeafZones());
  std::vector<int64_t> ascending;
  std::vector<int64_t> descending;
  for (int64_t rank = 0; rank < reader.numLeafZones(); rank++) {
    const auto& meta = reader.leafMeta();
    EXPECT_EQ(zones[(size_t)rank].min, meta.leafZone(rank).min);
    EXPECT_EQ(zones[(size_t)rank].max, meta.leafZone(rank).max);
    ascending.push_back(meta.leafByMinAscending(rank));
    descending.push_back(meta.leafByMaxDescending(rank));
  }
  EXPECT_EQ((std::vector<int64_t>{6, 4, 1, 3, 8, 0, 2, 5, 9, 7}), ascending);
  EXPECT_EQ((std::vector<int64_t>{3, 5, 8, 0, 1, 9, 7, 2, 4, 6}), descending);
  EXPECT_EQ((field_parts::ScalarBounds{-2, 12}), data.bounds);
}

// A copied block carries its payload and zones. The leaf orders and sketch
// span the concatenated output, including the tail that needs encoding.
TEST_F(IntColTest, leafVisitOrdersAfterMerge) {
  TestIndex testIndex;
  TestField field(testIndex, "foo_i");
  std::vector<int64_t> expected;
  constexpr int block = IntColWriter::BLOCK_SIZE;
  for (int seg = 0; seg < 2; ++seg) {
    field.startIndexing();
    SplitMix64 random(157 + seg);
    for (int doc = 0; doc < block * 3 + seg * 99; ++doc) {
      int64_t value = doc < block ? 0 : doc < block * 2 ? doc * 13 : (int64_t)random();
      field.add(doc, value);
      expected.push_back(value);
    }
    testIndex.flush();
  }
  int64_t copied = 0;
  Signal::listen("mergeNumericBlocksCopied", [&](void* blocks, void*, void*) -> void* {
    copied += *(int64_t*)blocks;
    return nullptr;
  });
  auto clean = scope_guard([] { Signal::unlisten("mergeNumericBlocksCopied"); });
  testIndex.iw->mergeSegments();
  ASSERT_EQ(6, copied);
  field.startReading();
  ASSERT_TRUE(field.nextSegment());
  ASSERT_EQ(1, testIndex.reader->segments().size());
  ASSERT_EQ(expected.size(), field.colReader->numValues());
  expectLeafVisitOrders(*field.colReader);
  IntColReader::SparseValues values(*field.colReader);
  for (size_t rank = 0; rank < expected.size(); ++rank) ASSERT_EQ(expected[rank], values.valueAt(rank)) << rank;
  expectValueSketch(*field.colReader, expected);
}

TEST_F(IntColTest, shiftedNumericMergeMatchesFreshColumnBytes) {
  CollectionHelper source("shifted_numeric"), fresh("fresh_numeric");
  auto writer = source.getIndexWriter();
  writer->setMergeFactor(1000);
  CollectionHelper::UpdateBuilder survivors, deletions;
  SplitMix64 random(2147);
  constexpr int block = IntColWriter::BLOCK_SIZE;
  for (int seg = 0; seg < 3; ++seg) {
    CollectionHelper::UpdateBuilder input;
    int docs = (seg == 0 ? 2 : 1) * block + 77 + seg * 29;
    for (int doc = 0; doc < docs; ++doc) {
      auto bits = random();
      int64_t value = seg == 0 ? (int64_t)(bits % 17) : seg == 1 ? doc / 31 : (int64_t)bits;
      double price = (double)(value % 1048576) / 8;
      auto id = fmt::format("{}-{}", seg, doc);
      auto json = fmt::format(R"({{"id":"{}","dense_i":{},"items_nested":[{{"price_d":{}}},{{"price_d":{}}}])",
                              id, value, price, -price);
      if (bits % 5 != 0) {
        if (seg == 0) json += fmt::format(R"(,"sparse_is":[{}])", value);
        else json += fmt::format(R"(,"sparse_is":[{},{}])", value, value / 2);
      }
      json += '}';
      auto add = [&](auto& out) { out.addRaw([&](auto& map, auto& arena) {
        ASSERT_TRUE(api::read_json(map, json, arena));
      }); };
      add(input);
      if (seg == 2 && (doc & 1) != 0) deletions.remove(id);
      else add(survivors);
    }
    ASSERT_TRUE(source.submit(input.commit()).success);
  }
  ASSERT_TRUE(fresh.submit(survivors.commit()).success);
  ASSERT_TRUE(source.submit(deletions.commit(true, 1)).success);
  auto merged = writer->snapshots.readers.getReader();
  auto indexed = fresh.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, merged->segments().size());
  OperationReadScope reads;
  auto bytes = [&](PostingsReader& reader, field_parts::Slice part, PartKind kind) {
    if (!part) return std::string{};
    auto data = reads.scope.pin(reader.core().part(part, kind).whole());
    return std::string(data.data(), data.size());
  };
  for (auto [path, name] : std::array{
           std::pair{"", "dense_i"}, std::pair{"", "sparse_is"},
           std::pair{"items_nested", "items_nested.price_d"}}) {
    SCOPED_TRACE(name);
    auto& a = *merged->segments()[0].segmentCore().spaceReader(path);
    auto& b = *indexed->segments()[0].segmentCore().spaceReader(path);
    ASSERT_EQ(b.maxDoc(), a.maxDoc());
    auto* actual = a.fieldInfo(name);
    auto* expected = b.fieldInfo(name);
    ASSERT_NE(nullptr, actual);
    ASSERT_NE(nullptr, expected);
    EXPECT_EQ(expected->docsWithField, actual->docsWithField);
    EXPECT_EQ(expected->numValues, actual->numValues);
    EXPECT_EQ(*expected->scalarBounds(), *actual->scalarBounds());
    EXPECT_TRUE(bytes(a, actual->numberColumn()->blocks(), PartKind::COLUMN)
             == bytes(b, expected->numberColumn()->blocks(), PartKind::COLUMN));
    EXPECT_TRUE(bytes(a, actual->numberColumn()->index(), PartKind::COLUMN_INDEX)
             == bytes(b, expected->numberColumn()->index(), PartKind::COLUMN_INDEX));
    EXPECT_TRUE(bytes(a, actual->docsBitmap(), PartKind::DOCS_BITMAP)
             == bytes(b, expected->docsBitmap(), PartKind::DOCS_BITMAP));
    EXPECT_TRUE(bytes(a, actual->endValueRanks(), PartKind::COLUMN)
             == bytes(b, expected->endValueRanks(), PartKind::COLUMN));
  }
}

// Sketch estimates: exact on a column the tails cover, ties included; on a
// larger one, within the tails' spacing of the truth there and within a
// few percent in the bulk, for a ramp, a uniform scatter, and a third of the
// values tied (the tie keeps its mass at its value). Monotone, and inverse:
// countBelow(valueAt(r)) <= r < countBelow(valueAt(r) + 1) up to rounding.
TEST_F(IntColTest, valueSketchEstimates) {
  constexpr int64_t kTail = NumColumnFormat::SKETCH_TAIL;
  auto check = [&](std::span<const int64_t> values, auto&& more) {
    RAMDir dir;
    auto file = dir.createFile("numeric");
    OutputStream out(file.get());
    IntColWriter writer(out, true);
    for (int64_t value : values) writer.addInt64(value);
    auto data = writer.finish();
    out.close();
    dir.finishFile(*file);
    auto in = dir.openFile("numeric");
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
    InputStream input = InputStream(hold.data(), hold.data() + hold.size());
    IntColReader reader(std::span(input.ptr(data.columnLoc), data.blocksBytes),
                        std::span(input.ptr(data.columnLoc + data.columnMetaOff), data.indexBytes),
                        data.numValues);
    auto sorted = expectValueSketch(reader, values);
    auto sketch = reader.leafMeta().valueSketch();
    int64_t n = (int64_t)sorted.size();
    auto trueBelow = [&](int64_t v) {
      return (double)(std::lower_bound(sorted.begin(), sorted.end(), v)
                      - sorted.begin());
    };
    auto tolerance = [&](double rank) {
      double fromEnd = std::min(rank, (double)n - rank);
      return fromEnd < (double)kTail ? sketchTailTolerance(fromEnd) + 1
                                     : (double)n / 25;
    };
    double previous = -1;
    int64_t step = std::max<int64_t>(1, (sorted.back() - sorted.front()) / 4999);
    for (int64_t v = sorted.front() - 2; v <= sorted.back() + 2; v += step) {
      double truth = trueBelow(v);
      double below = sketch.countBelow(v);
      EXPECT_NEAR(truth, below, tolerance(truth)) << "v=" << v;
      EXPECT_GE(below, previous) << "v=" << v;
      previous = below;
    }
    for (double r = 0; r < (double)n; r += std::max(1.0, (double)n / 1001)) {
      int64_t v = sketch.valueAt(r);
      EXPECT_LE(sketch.countBelow(v), r + 1) << "r=" << r;
      EXPECT_GT(sketch.countBelow(v + 1), r - 1) << "r=" << r;
    }
    more(sketch, trueBelow);
  };
  auto none = [](auto&, auto&) {};

  // The tails cover every value: exact, ties at 7 and at the extremes.
  std::vector<int64_t> small = {9, 7, 3, 7, 7, -4, 12, 7, 3, 12};
  check(small, [&](auto& sketch, auto&) {
    EXPECT_EQ(8, sketch.size());
    EXPECT_EQ(3, sketch.countBelow(7));
    EXPECT_EQ(7, sketch.countBelow(8));
    EXPECT_EQ(-4, sketch.valueAt(0));
    EXPECT_EQ(7, sketch.valueAt(3));
    EXPECT_EQ(7, sketch.valueAt(6.5));
    EXPECT_EQ(9, sketch.valueAt(7));
    EXPECT_EQ(12, sketch.valueAt(9.9));
  });

  constexpr int64_t kN = 300000;
  std::vector<int64_t> ramp(kN);
  std::iota(ramp.begin(), ramp.end(), 1000000);
  check(ramp, none);

  std::vector<int64_t> scatter(kN);
  for (int64_t i = 0; i < kN; i++) {
    scatter[(size_t)i] = (int64_t)(((uint32_t)i * 2654435761u) % 1000003);
  }
  check(scatter, none);

  // A third of the values tie at 500000; the rest ramp around them.
  std::vector<int64_t> tied(kN);
  for (int64_t i = 0; i < kN; i++) {
    tied[(size_t)i] = i % 3 == 0 ? 500000 : i * 5;
  }
  check(tied, [&](auto& sketch, auto& trueBelow) {
    double mass = sketch.countBelow(500001) - sketch.countBelow(500000);
    EXPECT_NEAR(trueBelow(500001) - trueBelow(500000), mass, kN / 25);
    EXPECT_EQ(500000, sketch.valueAt(trueBelow(500000) + mass / 2));
  });

  // Short runs far apart: each is within tolerance of the line through the
  // others, and keeps its count. The order of the values does not matter.
  std::vector<int64_t> steps(16384);
  for (int64_t i = 0; i < (int64_t)steps.size(); i++) steps[(size_t)i] = i / 256 * 1000;
  for (bool shuffled : {false, true}) {
    if (shuffled) std::shuffle(steps.begin(), steps.end(), std::mt19937_64(7));
    check(steps, [&](auto& sketch, auto&) {
      EXPECT_EQ(128, sketch.size());
      for (int64_t v = 0; v < 64000; v += 1000) {
        EXPECT_NEAR(256, sketch.countBelow(v + 1) - sketch.countBelow(v), 4) << "v=" << v;
      }
      EXPECT_EQ(256, sketch.countBelow(32001) - sketch.countBelow(32000));
    });
  }

  // A jump between two sampled ranks: their spacing and the thinning compound.
  std::vector<int64_t> jump(30000);
  for (int64_t r = 0; r < (int64_t)jump.size(); r++) {
    jump[(size_t)r] = 8193 <= r && r < 8712 ? 8711000 + (r - 8193) : 1000 * r;
  }
  check(jump, none);

  // Rising and falling streams fill the high or the low tail on every
  // value; the selection trims keep them exact.
  std::vector<int64_t> falling(ramp.rbegin(), ramp.rend());
  check(falling, none);
}

// thinSketch against the points it is given: the ends stay, every run of equal
// values keeps both of its own, and the rank read at any point's value is within
// 1/SKETCH_TOLERANCE of its distance from the nearer end, or under one.
TEST_F(IntColTest, thinSketchKeepsRanksAndSteps) {
  using Point = NumColumnFormat::SketchPoint;
  auto thin = [](const std::vector<Point>& points) {
    auto kept = points;
    NumColumnFormat::thinSketch(kept);
    EXPECT_EQ(points.front().rank, kept.front().rank);
    EXPECT_EQ(points.back().rank, kept.back().rank);
    int64_t last = points.back().rank;
    NumColumnFormat::ValueSketch sketch((const char*)kept.data(), (int64_t)kept.size(), last + 1);
    auto keeps = [&](const Point& p) {
      auto at = std::ranges::lower_bound(kept, p.rank, {}, &Point::rank);
      return at != kept.end() && at->rank == p.rank && at->value == p.value;
    };
    for (size_t i = 0, end; i < points.size(); i = end) {
      for (end = i + 1; end < points.size() && points[end].value == points[i].value;) end++;
      if (end - i > 1) {
        EXPECT_TRUE(keeps(points[i]) && keeps(points[end - 1])) << "rank=" << points[i].rank;
      }
      double tolerance = (double)std::min(points[i].rank, last - points[i].rank) / NumColumnFormat::SKETCH_TOLERANCE;
      EXPECT_NEAR((double)points[i].rank, sketch.countBelow(points[i].value), std::max(1.0, tolerance) + 1e-6)
          << "rank=" << points[i].rank;
    }
    return kept.size();
  };

  std::vector<Point> ramp, constant, steps;
  for (int64_t i = 0; i < 100000; i++) {
    ramp.push_back({i, i * 7 - 50000});
    constant.push_back({i, 42});
    steps.push_back({i, i / 100 * 1000});
  }
  EXPECT_EQ(2u, thin(ramp));
  EXPECT_EQ(2u, thin(constant));
  EXPECT_EQ(2000u, thin(steps));
  EXPECT_EQ(1u, thin({{0, 5}}));
  EXPECT_EQ(2u, thin({{0, INT64_MIN}, {9, INT64_MAX}}));

  // Random spacing, runs and jumps, up to the whole int64 range.
  std::mt19937_64 random(7);
  for (int round = 0; round < 500; round++) {
    std::vector<Point> points;
    Point p{0, round % 2 ? INT64_MIN : -1000};
    for (int i = 0; i < 300; i++) {
      points.push_back(p);
      p.rank += 1 + (int64_t)(random() % (random() % 8 ? 4 : 500));
      uint64_t gap = random() % 3 == 0 ? 0 : random() % 20 ? random() % 1000 : random() >> 10;
      if ((uint64_t)INT64_MAX - (uint64_t)p.value > gap) p.value = (int64_t)((uint64_t)p.value + gap);
    }
    thin(points);
  }
}

// The sample between the tails does not follow the order of the values: columns
// that repeat in step with a power of two, sorted, reversed, shuffled and constant
// ones read alike. The sketch depends on the values only, not on how they are added.
TEST_F(IntColTest, valueSketchSamplesAnyOrder) {
  using Point = NumColumnFormat::SketchPoint;
  auto sketchOf = [](std::span<const int64_t> values, size_t chunk) {
    NumColumnFormat::ValueSketcher sketcher;
    for (size_t i = 0; i < values.size(); i += chunk) {
      sketcher.add(values.subspan(i, std::min(chunk, values.size() - i)));
    }
    return sketcher.finish();
  };
  auto check = [&](const std::vector<int64_t>& values) {
    auto points = sketchOf(values, values.size());
    for (size_t chunk : {1, 128, 1000}) {
      EXPECT_TRUE(std::ranges::equal(points, sketchOf(values, chunk), [](const Point& a, const Point& b) {
        return a.rank == b.rank && a.value == b.value;
      })) << "chunk=" << chunk;
    }
    auto sorted = values;
    std::ranges::sort(sorted);
    int64_t n = (int64_t)values.size();
    EXPECT_EQ(sorted.front(), points.front().value);
    EXPECT_EQ(sorted.back(), points.back().value);
    NumColumnFormat::ValueSketch sketch((const char*)points.data(), (int64_t)points.size(), n);
    double worst = 0;
    for (int64_t i = 0; i < n; i++) {
      if (i > 0 && sorted[(size_t)i] == sorted[(size_t)i - 1]) continue;
      worst = std::max(worst, std::abs(sketch.countBelow(sorted[(size_t)i]) - (double)i));
    }
    EXPECT_LE(worst, (double)n / 25);
    return points.size();
  };

  // 2,047 to 2,049 values: the first doubling of the stride.
  for (int64_t n : {1, 2047, 2048, 2049, 65536, 300000}) {
    SCOPED_TRACE(n);
    for (int64_t period : {4, 64, 1024, 4096}) {
      SCOPED_TRACE(period);
      std::vector<int64_t> flags, cycle;
      for (int64_t i = 0; i < n; i++) {
        flags.push_back(i % period == 0);
        cycle.push_back(i % period < period / 4 ? i : 1000000 + i % period);
      }
      check(flags);
      check(cycle);
    }
    std::vector<int64_t> values;
    for (int64_t i = 0; i < n; i++) values.push_back(i * i);
    check(values);
    std::ranges::reverse(values);
    check(values);
    std::ranges::shuffle(values, std::mt19937_64(7));
    check(values);
    EXPECT_EQ(std::min<size_t>((size_t)n, 2), check(std::vector<int64_t>((size_t)n, 42)));
  }
  // The ones start at rank 49152, the last a tail holds exactly.
  std::vector<int64_t> quarter;
  for (int64_t i = 0; i < 65536; i++) quarter.push_back(i % 4 == 0);
  auto points = sketchOf(quarter, quarter.size());
  NumColumnFormat::ValueSketch sketch((const char*)points.data(), (int64_t)points.size(), 65536);
  EXPECT_NEAR(49152, sketch.countBelow(1), 65536.0 / 25);
}

// Only the columns field-sort planning reads persist a value sketch: a
// single-valued INT column, flushed or merged. A multi-valued one writes an
// empty sketch and keeps its bounds in the field record.
TEST_F(IntColTest, valueSketchOnlyForSortableColumns) {
  CollectionHelper helper("sketch_presence");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  for (int32_t seg = 0; seg < 2; seg++) {
    std::vector<Doc> docs;
    for (int64_t v = 0; v < 700; v++) {
      docs.push_back(flatdoc("id", std::to_string(seg * 700 + v), "one_i",
                             v * 3 + seg, "many_is",
                             std::vector<int64_t>{v, -v}));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto expectSketches = [&](size_t segments) {
    auto reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(segments, reader->segments().size());
    for (auto& segment : reader->segments()) {
      for (std::string_view field : {"one_i", "many_is"}) {
        auto* fieldReader = segment.postingsReader().fieldInfo(field);
        ASSERT_TRUE((fieldReader != nullptr));
        const auto& fieldInfo = *fieldReader;
        IntColReader column(segment.postingsReader(), fieldInfo);
        const auto& sketch = column.leafMeta().valueSketch();
        EXPECT_EQ(field == "one_i", !sketch.empty()) << field;
        if (field == "one_i") {
          EXPECT_EQ(column.numValues(), sketch.values());
        } else {
          const auto* bounds = fieldInfo.scalarBounds();
          ASSERT_NE(nullptr, bounds);
          EXPECT_EQ((field_parts::ScalarBounds{-699, 699}), *bounds);
        }
      }
    }
  };
  expectSketches(2);
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  expectSketches(1);
}

// Zone statistics separate time-ordered from shuffled timestamps whatever the
// block count, and count the block encodings: FOR only first, as internal
// columns write them, then the kinds a field's value column may take.
TEST_F(IntColTest, zoneStats) {
  auto statsOf = [](std::span<const int64_t> values, NumColumnFormat::BlockCodecs codecs = {}) {
    return CodecColumn(values, codecs).reader->zoneStats();
  };

  // Millisecond timestamps about a second apart, with jitter.
  int64_t blocks = 200;
  std::vector<int64_t> times;
  for (int64_t i = 0; i < blocks * (int64_t)IntColReader::BLOCK_SIZE; i++) {
    times.push_back(1700000000000 + i * 1000 + (i * 7919) % 500);
  }
  auto sorted = statsOf(times);
  EXPECT_NEAR(1.0, sorted.zoneOverlap, 0.05);
  EXPECT_NEAR(1.0 / (double)blocks, sorted.meanBlockSpan, 0.001);
  EXPECT_EQ(1.0, sorted.tightBlocks);
  EXPECT_EQ(blocks, sorted.linearBlocks);
  EXPECT_LE(sorted.bitsPerValue, 10);  // the 500 ms jitter

  std::mt19937_64 rng(42);
  std::shuffle(times.begin(), times.end(), rng);
  auto shuffled = statsOf(times);
  EXPECT_GT(shuffled.zoneOverlap, 0.99 * (double)blocks);
  EXPECT_GT(shuffled.meanBlockSpan, 0.99);
  EXPECT_EQ(0.0, shuffled.tightBlocks);
  EXPECT_EQ(blocks, shuffled.offsetBlocks);
  EXPECT_GT(shuffled.bitsPerValue, 25);

  // A few sorted blocks are still recognizably ordered by their overlap,
  // though no block is under 1% of the span.
  times.resize(3 * IntColReader::BLOCK_SIZE);
  std::sort(times.begin(), times.end());
  auto few = statsOf(times);
  EXPECT_NEAR(1.0, few.zoneOverlap, 0.05);
  EXPECT_EQ(0.0, few.tightBlocks);

  std::vector<int64_t> same(5000, 42);
  auto constant = statsOf(same);
  EXPECT_EQ(0.0, constant.zoneOverlap);
  EXPECT_EQ(1.0, constant.tightBlocks);
  EXPECT_EQ(2, constant.offsetBlocks);
  EXPECT_EQ(0.0, constant.bitsPerValue);

  std::vector<int64_t> wide = {std::numeric_limits<int64_t>::min(), 0,
                               std::numeric_limits<int64_t>::max()};
  auto raw = statsOf(wide);
  EXPECT_EQ(1, raw.rawBlocks);
  EXPECT_EQ(64.0, raw.bitsPerValue);
  EXPECT_EQ(1.0, raw.zoneOverlap);

  // Codec kinds change the counts and the payload, not the zones.
  constexpr size_t N = 3 * IntColReader::BLOCK_SIZE;
  auto corpora = numericCorpora(N);
  auto kindStats = [&](std::string_view name) {
    const auto& values = std::ranges::find(corpora, name, &NumericCorpus::name)->values;
    auto off = statsOf(values);
    auto on = statsOf(values, codecsFor(NumColumnFormat::ValueDomain::INT));
    EXPECT_EQ(off.min, on.min) << name;
    EXPECT_EQ(off.max, on.max) << name;
    EXPECT_EQ(off.zoneOverlap, on.zoneOverlap) << name;
    EXPECT_EQ(off.tightBlocks, on.tightBlocks) << name;
    EXPECT_LT(on.bitsPerValue, off.bitsPerValue) << name;
    return on;
  };
  auto runs = kindStats("clustered_codes");
  EXPECT_EQ(3, runs.runsBlocks);
  EXPECT_LT(runs.bitsPerValue, 1);  // a value and an end per run of 100 to 400
  auto dict = kindStats("status_codes");
  EXPECT_EQ(3, dict.dictBlocks);
  EXPECT_GT(dict.bitsPerValue, 2);  // 2-bit codes and a 4-entry dictionary
  EXPECT_LT(dict.bitsPerValue, 2.1);
  auto patched = kindStats("outliers");
  EXPECT_EQ(3, patched.patchedBlocks);
  EXPECT_EQ(0, patched.offsetBlocks + patched.linearBlocks + patched.rawBlocks
                   + patched.dictBlocks + patched.runsBlocks);
}

TEST_F(IntColTest, wrappingBaseBitPattern) {
  // Literal normalized quotients q=[0,0,2], min=INT64_MIN, gcd=1. The fit
  // lowers the intercept to -1 and therefore needs an unsigned wrapping base.
  std::array<char, 16> payload{};
  LinearPack::Writer writer(payload.data(), 1);
  writer.append(1);
  writer.append(0);
  writer.append(1);
  writer.finish(false);

  NumBlockInfo info;
  info.setPayload(0, 1);
  info.baseBits = (uint64_t)std::numeric_limits<int64_t>::min() +
      std::numeric_limits<uint64_t>::max();
  info.gcd = 1;
  info.scaledSlope = 1 << NumColumnFormat::SLOPE_SHIFT;

  NumColumn column(payload.data(), (const char*)&info, 3);
  EXPECT_EQ(column.valueAt(0), std::numeric_limits<int64_t>::min());
  EXPECT_EQ(column.valueAt(1), std::numeric_limits<int64_t>::min());
  EXPECT_EQ(column.valueAt(2), std::numeric_limits<int64_t>::min() + 2);

  int64_t decoded[NumColumn::BULK_SIZE];
  uint32_t count;
  EXPECT_EQ(column.decodeFrame(1, decoded, count), 0);
  ASSERT_EQ(count, 3);
  EXPECT_EQ(decoded[0], std::numeric_limits<int64_t>::min());
  EXPECT_EQ(decoded[1], std::numeric_limits<int64_t>::min());
  EXPECT_EQ(decoded[2], std::numeric_limits<int64_t>::min() + 2);
}

TEST_F(IntColTest, wideRangeUnalignedAdvance) {
  // raw64 (>32-bit-residual) blocks decode 128-value sub-blocks. An advance
  // into the middle of a sub-block must copy from the 128-aligned base, not
  // the requested rank (regression: every value shifted by index minus base).
  TestIndex testIndex;
  TestField f(testIndex, "foo_i");
  f.startIndexing();
  const int32_t N = 400;
  auto expected = [](int32_t doc) {
    return (int64_t)doc * (int64_t(1) << 40) + doc % 3;  // gcd 1, range > 2^32
  };
  for (int32_t doc = 0; doc < N; doc++) f.add(doc, expected(doc));
  testIndex.flush();

  f.startReading();
  ASSERT_EQ(0, f.nextDoc());
  ASSERT_EQ(expected(0), f.val());
  for (int32_t target : {5, 130, 131, 259, 300, 399}) {
    ASSERT_EQ(target, f.iter->advance(target));
    ASSERT_EQ(expected(target), f.iter->value()) << "doc " << target;
  }
}

TEST_F(IntColTest, basic2) {
  TestIndex testIndex;
  std::vector<FieldAndValues> fvs;
  fvs.emplace_back(FieldAndValues{TestField(testIndex, "foo_i"),
                                  std::make_unique<IntSeq>(0,4),
                                  std::make_unique<IntSeq>(0,4)
  });
  addIntFields(testIndex, fvs);
  testIndex.flush();
  testIndex.initReader();
  verifyIntFields(testIndex, fvs);
}

TEST_F(IntColTest, basicMerge) {
  TestIndex testIndex;
  TestField f(testIndex, "foo_i");
  f.startIndexing();
  f.add(0, 5);
  testIndex.flush();
  f.startIndexing();
  f.add(0, 7);
  testIndex.flush();

  testIndex.iw->mergeSegments();

  f.startReading();

  ASSERT_EQ(2, testIndex.reader->maxDoc());
  ASSERT_EQ(1, testIndex.reader->segments().size());
  ASSERT_EQ(0, f.nextDoc());
  ASSERT_EQ(5, f.val());
  ASSERT_EQ(1, f.nextDoc());
  ASSERT_EQ(7, f.val());
  ASSERT_EQ(-1, f.nextDoc());

  // test merging of fields that are only in one segment or another
  TestField f2(testIndex, "foo2_i");
  f2.startIndexing();
  f2.add(5, 77);

  testIndex.flush();
  testIndex.iw->mergeSegments();

  f2.startReading();
  ASSERT_EQ(8, testIndex.reader->maxDoc());
  ASSERT_EQ(1, testIndex.reader->segments().size());
  f.startReading();
  ASSERT_EQ(0, f.nextDoc());
  ASSERT_EQ(5, f.val());
  ASSERT_EQ(1, f.nextDoc());
  ASSERT_EQ(7, f.val());
  ASSERT_EQ(-1, f.nextDoc());

  ASSERT_EQ(7, f2.nextDoc());
  ASSERT_EQ(77, f2.val());
  ASSERT_EQ(-1, f2.nextDoc());
}

TEST_F(IntColTest, rand) {
  TestIndex testIndex;

  std::vector<FieldAndValues> fvs;
  int nFields = 10;
  int maxDoc = 65536 * 10;

  for (int i=0; i<nFields; i++) {
    int maxGap=rng.rint(1000)+1;
    // TODO: test a variety of patterns on both docids and values
    fvs.emplace_back(FieldAndValues{TestField(testIndex, "field_"+std::to_string(i)+"_i"),
                      std::make_unique<IncreasingRandomInts>(rng(), 1000000000, 0, maxDoc, maxGap),
                      std::make_unique<RandomInts>(rng(), 1000)});
  }

  addIntFields(testIndex, fvs);
  testIndex.flush();
  testIndex.initReader();
  verifyIntFields(testIndex, fvs);
}

TEST_F(IntColTest, textLen) {
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_w");
    f.startIndexing();
    f.add(1, "now is the time");
    f.add(3, "");
    f.add(5, "hi");
    testIndex.flush();
    f.startReading();

    ASSERT_EQ(1, f.nextDoc());
    ASSERT_EQ(4, f.val());
    ASSERT_EQ(3, f.nextDoc());
    ASSERT_EQ(0, f.val());
    ASSERT_EQ(5, f.nextDoc());
    ASSERT_EQ(1, f.val());
    ASSERT_EQ(-1, f.nextDoc());
  }

  // test for dense (all-docs-set)
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_w");
    f.startIndexing();
    f.add(0, "now is the time");
    f.add(1, "");
    f.add(2, "hi");
    testIndex.flush();
    f.startReading();

    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(4, f.val());
    ASSERT_EQ(1, f.nextDoc());
    ASSERT_EQ(0, f.val());
    ASSERT_EQ(2, f.nextDoc());
    ASSERT_EQ(1, f.val());
    ASSERT_EQ(-1, f.nextDoc());
  }


}

TEST_F(IntColTest, testMono) {
  {
    RAMDir dir;
    auto file = dir.createFile("mono");
    OutputStream out(file.get());
    MemPool pool;
    MonoWriter w(pool, out);
    w.addInt64(10);
    w.addInt64(25); // +5 over line
    w.addInt64(28); // -2 over line
    w.addInt64(40);
    // total range of 7 for deltas from expected means bits should be 3.
    auto data = w.finish();
    out.close();
    dir.finishFile(*file);

    auto in = dir.openFile("mono");
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
    InputStream is = InputStream(hold.data(), hold.data() + hold.size());
    MonoReader r(is, data.columnLoc, data.columnMetaOff, data.numValues);

    ASSERT_EQ(data.numValues, r.numValues());
    ASSERT_EQ(10, r.valueAt(0));
    ASSERT_EQ(25, r.valueAt(1));
    ASSERT_EQ(28, r.valueAt(2));
    ASSERT_EQ(40, r.valueAt(3));
  }

  // test a single value (special case because you can't take the slope)
  {
    RAMDir dir;
    auto file = dir.createFile("mono");
    OutputStream out(file.get());
    MemPool pool;
    MonoWriter w(pool, out);
    w.addInt64(123);
    // total range of 7 for deltas from expected means bits should be 3.
    auto data = w.finish();
    out.close();
    dir.finishFile(*file);

    auto in = dir.openFile("mono");
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
    InputStream is = InputStream(hold.data(), hold.data() + hold.size());
    //   MonoReader(InputStream& columnIS, int64_t loc, int64_t metaOff, int64_t nValues) : nValues(nValues)

    MonoReader r(is, data.columnLoc, data.columnMetaOff, data.numValues);

    ASSERT_EQ(data.numValues, r.numValues());
    ASSERT_EQ(123, r.valueAt(0));
  }
}

TEST_F(IntColTest, basicDelete) {
  TestIndex testIndex;
  TestField f(testIndex, "foo_i");
  f.startIndexing();
  f.add(0, 10);
  f.add(1, 20);
  testIndex.deleteDoc(1);
  testIndex.flush();
  f.startReading();
  ASSERT_EQ(0, f.nextDoc());
  ASSERT_EQ(10, f.val());
  ASSERT_EQ(-1, f.nextDoc());
}

TEST_F(IntColTest, testMonoRepeatedValues) {
  // Test case with repeated values [1, 1, 3]
  RAMDir dir;
  auto file = dir.createFile("mono");
  OutputStream out(file.get());
  MemPool pool;
  MonoWriter w(pool, out);
  
  // Add the problematic sequence
  w.addInt64(1);
  w.addInt64(1);
  w.addInt64(3);
  
  auto data = w.finish();
  out.close();
  dir.finishFile(*file);
  
  auto in = dir.openFile("mono");
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
  InputStream is = InputStream(hold.data(), hold.data() + hold.size());
  MonoReader r(is, data.columnLoc, data.columnMetaOff, data.numValues);
  
  ASSERT_EQ(data.numValues, r.numValues());
  ASSERT_EQ(1, r.valueAt(0)) << "First value should be 1";
  ASSERT_EQ(1, r.valueAt(1)) << "Second value should be 1";
  ASSERT_EQ(3, r.valueAt(2)) << "Third value should be 3";
}

// valuesAt resolves one descriptor for the adjacent pair, so the pair that
// straddles a block boundary takes a different path than the rest. Check every
// rank across three blocks; nothing else calls valuesAt directly.
TEST_F(IntColTest, monoValuesAtSpansBlockBoundaries) {
  RAMDir dir;
  auto file = dir.createFile("mono");
  OutputStream out(file.get());
  MemPool pool;
  MonoWriter writer(pool, out);

  const int64_t n = 2 * (int64_t)MonoReader::BLOCK_SIZE + 37;
  std::vector<int64_t> expected((size_t)n);
  int64_t acc = 0;
  for (int64_t i = 0; i < n; i++) {
    acc += 1 + i % 5;  // increasing with a non-constant step
    expected[(size_t)i] = acc;
    writer.addInt64(acc);
  }
  auto data = writer.finish();
  out.close();
  dir.finishFile(*file);

  auto in = dir.openFile("mono");
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
  InputStream input = InputStream(hold.data(), hold.data() + hold.size());
  MonoReader reader(input, data.columnLoc, data.columnMetaOff, data.numValues);

  EXPECT_EQ(reader.valuesAt(0),
            std::make_pair((int64_t)0, expected[0]));
  for (int64_t i = 1; i < n; i++) {
    EXPECT_EQ(reader.valuesAt(i),
              std::make_pair(expected[(size_t)i - 1], expected[(size_t)i]))
        << "rank " << i;
  }
}

TEST_F(IntColTest, monoFractionalSlope) {
  RAMDir dir;
  auto file = dir.createFile("mono");
  OutputStream out(file.get());
  MemPool pool;
  MonoWriter writer(pool, out);

  std::vector<int64_t> expected(MonoReader::BLOCK_SIZE);
  for (int64_t i = 0; i < (int64_t)expected.size(); i++) {
    expected[(size_t)i] = i * 15 / 2;
    writer.addInt64(expected[(size_t)i]);
  }
  auto data = writer.finish();
  out.close();
  dir.finishFile(*file);

  auto in = dir.openFile("mono");
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
  InputStream input = InputStream(hold.data(), hold.data() + hold.size());
  NumBlockInfo info;
  memcpy(&info,
         input.ptr(data.columnLoc + data.columnMetaOff), sizeof(info));
  EXPECT_GT(info.scaledSlope, 7 * (int64_t)(1LL << NumColumnFormat::SLOPE_SHIFT));
  EXPECT_LT(info.scaledSlope, 8 * (int64_t)(1LL << NumColumnFormat::SLOPE_SHIFT));
  EXPECT_LE(info.bits(), 1);

  MonoReader reader(
      input, data.columnLoc, data.columnMetaOff, data.numValues);
  for (int64_t i = 0; i < data.numValues; i++) {
    EXPECT_EQ(reader.valueAt(i), expected[(size_t)i]);
  }
}

TEST_F(IntColTest, testMonoBig) {
  std::vector<int64_t> vals;

  for (int iter=0; iter<2; iter++) {
    vals.clear();
    auto nVals = rng.rint(1u,MonoReader::BLOCK_SIZE * 3 + 10);
    size_t bits;
    int64_t val = 0;
    int64_t maxVal = 0;

    RAMDir dir;
    auto file = dir.createFile("mono");
    OutputStream out(file.get());
    out.writeStr("SOMETHING");
    MemPool pool;
    MonoWriter w(pool, out);

    for (auto i = 0u; i < nVals; i++) {
      // when we go to a new block, pick a new max bit width
      if (i % MonoReader::BLOCK_SIZE == 0) {
        rng = Rng(rng());
        bits = rng.rint((uint64_t)0, (uint64_t)(sizeof(int32_t)+10));
        maxVal = 1 << bits;
      }
      int64_t delta = rng.rint((int64_t)0, maxVal);
      val += delta;
      vals.push_back(val);
      w.addInt64(val);
    }

    auto data = w.finish();
    ASSERT_EQ(data.numValues, nVals);
    out.close();
    dir.finishFile(*file);

    auto in = dir.openFile("mono");
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
    InputStream is = InputStream(hold.data(), hold.data() + hold.size());
    MonoReader r(is, data.columnLoc, data.columnMetaOff, data.numValues);

    // confirm stateless value retrieval
    for (auto i = 0u; i < nVals; i++) {
      ASSERT_EQ(vals[i], r.valueAt(i));
    }

    // confirm stateful (iterator) value retrieval
    MonoReader::BulkValues bulk(r);

    /*
    // temp stateful in-order valueAt
    for (auto i = 0u; i < nVals; i++) {
      ASSERT_EQ(vals[i], bulk.valueAt(i)) << "Mismatch at index " << i;
    }
    */

    for (auto i = 0u; i < nVals; i++) {
      bulk.advance(i);
      ASSERT_EQ(i, bulk.index());
      ASSERT_EQ(vals[i], bulk.value()) << "Mismatch at index " << i;
      ASSERT_EQ(vals[i], bulk.valueAt(i));
    }

    // confirm stateful (iterator) random access
    for (auto i = 0u; i < nVals; i++) {
      auto idx = rng.rint(0u, nVals);
      ASSERT_EQ(vals[idx], bulk.valueAt(idx)) << "Mismatch at index " << idx;
    }

  }
}

// A column with a value on every doc is written dense (no docs-with-field
// bitset, value rank == doc id) by flush and by merge, including a merge whose
// deletes remove the only docs without a value.
TEST_F(IntColTest, denseAfterFlushAndMerge) {
  CollectionHelper helper("dense_int");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  auto expectDense = [&](std::vector<bool> dense, int64_t sum) {
    auto reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(dense.size(), reader->segments().size());
    for (size_t s = 0; s < dense.size(); s++) {
      auto& segment = reader->segments()[s];
      int32_t maxDoc = segment.maxDoc();
      for (std::string_view field : {"x_i", "xs_is"}) {
        auto* fieldInfo = segment.postingsReader().fieldInfo(field);
        ASSERT_TRUE(fieldInfo != nullptr);
        IntColReader column(segment.postingsReader(), *fieldInfo);
        EXPECT_EQ(!fieldInfo->endValueRanks(), column.leafMeta().leafSum(0).has_value());
        EXPECT_EQ(dense[s], column.docsReader().allRows()) << field << " " << s;
        EXPECT_EQ(dense[s], column.docsWithField() == maxDoc) << field;
      }
    }
    if (dense.size() != 1) return;
    auto& segment = reader->segments()[0];
    const auto& columnInfo = *segment.postingsReader().fieldInfo("x_i");
    IntColReader column(segment.postingsReader(),
                        columnInfo);
    IntColReader::SparseValues values(column);
    int64_t total = 0;
    for (int64_t rank = 0; rank < column.numValues(); rank++) {
      total += values.valueAt(rank);
    }
    EXPECT_EQ(sum, total);
  };
  auto many = [](std::initializer_list<int64_t> v) {
    return std::vector<int64_t>(v);
  };
  auto mergeAll = [&] {
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    return helper.submit(merge).success;
  };

  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "x_i", 1, "xs_is", many({1, 2})),
                               flatdoc("id", "b", "x_i", 2, "xs_is", many({3}))},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "c", "x_i", 3, "xs_is", many({4})),
                               flatdoc("id", "d")},
                              UpdateMessage::COMMIT).success);
  expectDense({true, false}, 0);

  ASSERT_TRUE(mergeAll());
  expectDense({false}, 6);

  ASSERT_TRUE(helper.index(flatdoc("id", "e", "x_i", 5, "xs_is", many({5, 6})),
                           UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteByIds({"d"}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(mergeAll());
  expectDense({true}, 11);

  ASSERT_TRUE(helper.index(flatdoc("id", "f", "x_i", 7, "xs_is", many({7})),
                           UpdateMessage::COMMIT).success);
  ASSERT_TRUE(mergeAll());
  expectDense({true}, 18);
}

// A field declared multi-valued stores leaf sums where every doc holds one value.
// Flush and merge agree on when, and an aggregate that reads the sums equals one
// that decodes the values.
TEST_F(IntColTest, leafSumsFollowTheValues) {
  constexpr int32_t DOCS = 3 * IntColWriter::BLOCK_SIZE;
  // Negative values, and sums past 64 bits in one leaf.
  auto valueOf = [](int64_t i) { return i % 1000 < 700 ? INT64_MAX - i * 7919 : -i * i; };
  for (bool deletes : {false, true}) {
    for (int multiSegment : {-1, 0, 1}) {
      SCOPED_TRACE(std::format("deletes={} multi={}", deletes, multiSegment));
      CollectionHelper helper("leaf_sums");
      helper.clear();
      auto writer = helper.getIndexWriter();
      writer->setMergeFactor(100);
      std::map<int64_t, std::vector<int64_t>> expected;
      for (int segment : {0, 1}) {
        std::vector<Doc> docs;
        for (int64_t i = segment * DOCS; i < (segment + 1) * DOCS; i++) {
          std::vector<int64_t> values{valueOf(i)};
          if (segment == multiSegment && i % 100 == 0) values.push_back(5);
          std::vector<int64_t> small{i % 1000 - 300};
          if (values.size() > 1) small.push_back(5000);
          docs.push_back(flatdoc("id", std::to_string(i), "x_is", values, "y_is", small));
          expected[i] = values;
        }
        ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      }
      if (deletes) {
        std::vector<std::string> ids;
        for (int64_t i = 50; i < 2 * DOCS; i += 5000) {
          ids.push_back(std::to_string(i));
          expected.erase(i);
        }
        ASSERT_TRUE(helper.deleteByIds(ids, UpdateMessage::COMMIT).success);
      }
      auto check = [&](std::vector<bool> sums) {
        auto reader = writer->snapshots.readers.getReader();
        ASSERT_EQ(sums.size(), reader->segments().size());
        for (size_t s = 0; s < sums.size(); s++) {
          auto& postings = reader->segments()[s].postingsReader();
          IntColReader column(postings, *postings.fieldInfo("x_is"));
          std::vector<int64_t> values((size_t)column.numValues());
          IntColReader::SparseValues stored(column);
          for (size_t i = 0; i < values.size(); i++) values[i] = stored.valueAt((int64_t)i);
          const auto& leaves = column.leafMeta();
          for (int64_t leaf = 0; leaf < leaves.numLeafZones(); leaf++) {
            ASSERT_EQ(sums[s], leaves.leafSum(leaf).has_value()) << s;
            if (!sums[s]) continue;
            __int128 total = 0;
            auto first = (size_t)(leaf * NumColumnFormat::LEAF_ZONE_SIZE);
            for (size_t i = first; i < std::min(first + (size_t)NumColumnFormat::LEAF_ZONE_SIZE, values.size()); i++) total += values[i];
            ASSERT_EQ(total, *leaves.leafSum(leaf)) << leaf;
          }
        }
        int64_t total = 0, count = 0;
        for (const auto& [id, values] : expected) {
          total += id % 1000 - 300 + (values.size() > 1 ? 5000 : 0);
          count += (int64_t)values.size();
        }
        std::array<std::string, 2> bodies;
        for (bool walk : {false, true}) {
          AggregateExecutionStats stats;
          SearchOverridesGuard guard(aggregateExecutionStatsForTests, disableColumnSummaryAggregatesForTests);
          aggregateExecutionStatsForTests = &stats;
          disableColumnSummaryAggregatesForTests = walk;
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(R"json({"ops":{"sum":"sum(sum(y_is))","avg":"sum(sum(y_is)) / sum(count(y_is))",
              "big_sum":"sum(sum(x_is))","big_avg":"sum(sum(x_is)) / sum(count(x_is))"}})json", req->rawRequest(), req->mr);
          req->collection("leaf_sums").execute(false);
          ASSERT_OK(req);
          const auto& ops = req->responses[0]->proto.ops;
          EXPECT_EQ(total, std::get<int64_t>(ops.at("sum")->kind));
          EXPECT_DOUBLE_EQ((double)total / (double)count, std::get<double>(ops.at("avg")->kind));
          EXPECT_EQ(!walk && std::ranges::count(sums, true) > 0, stats.summaryLeaves.load() > 0);
          bodies[walk] = canonicalJsonText(renderSearchResponseBody(req->responses[0]->proto));
        }
        EXPECT_EQ(bodies[1], bodies[0]);
      };
      bool single = multiSegment < 0;
      check({multiSegment != 0, multiSegment != 1});
      int64_t copied = 0;
      Signal::listen("mergeNumericBlocksCopied", [&](void* blocks, void*, void*) -> void* {
        copied += *(int64_t*)blocks;
        return nullptr;
      });
      auto cleanup = scope_guard([] { Signal::unlisten("mergeNumericBlocksCopied"); });
      CollectionHelper::UpdateBuilder merge;
      ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
      check({single});
      if (single && !deletes) { EXPECT_GT(copied, 0); }
    }
  }
}

TEST_F(IntColTest, exactLeafSumsFollowTheSketch) {
  constexpr int64_t LEAF = NumColumnFormat::LEAF_ZONE_SIZE;
  std::mt19937_64 random(7);
  std::vector<int64_t> values(2 * IntColReader::BLOCK_SIZE + 37);
  for (auto& value : values) value = (int64_t)random();
  std::fill_n(values.begin(), LEAF, INT64_MAX);
  std::fill_n(values.begin() + LEAF, LEAF, INT64_MIN);
  RAMDir dir;
  auto file = dir.createFile("numeric");
  OutputStream out(file.get());
  IntColWriter writer(out, true, true);
  for (int64_t value : values) writer.addInt64(value);
  auto data = writer.finish();
  out.close();
  dir.finishFile(*file);
  auto in = dir.openFile("numeric");
  OperationReadScope holdReads;
  auto bytes = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
  std::span index(bytes.data() + data.columnLoc + data.columnMetaOff, data.indexBytes);
  IntColReader reader(bytes.subspan(data.columnLoc, data.blocksBytes), index, data.numValues);
  expectLeafVisitOrders(reader);
  expectValueSketch(reader, values);
  const auto& leaves = reader.leafMeta();
  for (int64_t i = 0; i < leaves.numLeafZones(); i++) {
    __int128 expected = 0;
    for (int64_t rank = i * LEAF; rank < std::min((i + 1) * LEAF, data.numValues); rank++) {
      expected += values[rank];
    }
    ASSERT_TRUE(leaves.leafSum(i).has_value());
    EXPECT_EQ(expected, *leaves.leafSum(i));
  }
  // The full trailer can be omitted. A partial trailer is corrupt.
  ASSERT_FALSE(NumColumnFormat::LeafMeta::decode(index.first(index.size() - 1), data.numValues));
  auto noSums = NumColumnFormat::LeafMeta::decode(
      index.first(index.size() - leaves.numLeafZones() * sizeof(NumColumnFormat::LeafSum)), data.numValues);
  ASSERT_TRUE(noSums);
  EXPECT_FALSE(noSums->leafSum(0));
}

// forEachIntColBatch hands over exactly the values, and the missing count,
// of the doc walk, in its order, whatever the domain covers of each frame.
TEST_F(IntColTest, batchWalkMatchesDocWalk) {
  constexpr int32_t N = 3 * 4096 + 777;
  auto build = [](TestIndex& index, TestField& field, bool sparse) {
    field.startIndexing();
    for (int32_t doc = 0; doc < N; doc++) {
      if (!sparse || doc % 3 != 0) field.add(doc, (int64_t)doc * 31 % 1009 - 500);
    }
    index.flush();
    field.startReading();
    EXPECT_NE(-1, field.nextDoc());
  };
  TestIndex denseIndex, sparseIndex;
  TestField dense(denseIndex, "dense_i"), sparse(sparseIndex, "sparse_i");
  build(denseIndex, dense, false);
  build(sparseIndex, sparse, true);
  ASSERT_TRUE(dense.colReader->leafBounded());
  ASSERT_FALSE(sparse.colReader->leafBounded());

  auto walk = [](DocSet* domain, IntColReader& col, bool batch) {
    std::vector<int64_t> values;
    int64_t missing = 0;
    if (!batch) {
      forEachIntColValue(domain, col, N, missing,
                         [&](int32_t, int64_t v) { values.push_back(v); });
    } else {
      forEachIntColBatch(domain, col, N, missing, [&](std::span<const int64_t> span) {
        EXPECT_LE(span.size(), 1024u);
        values.insert(values.end(), span.begin(), span.end());
      });
    }
    return std::pair(std::move(values), missing);
  };

  RAMBitDocSet all(N), half(N), runs(N);
  for (int32_t doc = 0; doc < N; doc++) {
    all.mutableBits().set(doc);
    if (doc % 2 == 0) half.mutableBits().set(doc);
    // Whole frames in, whole frames out, and one frame with a hole.
    if ((doc / 128) % 3 != 0 && doc != 300) runs.mutableBits().set(doc);
  }
  for (DocSet* domain : std::initializer_list<DocSet*>{nullptr, &all, &half, &runs}) {
    auto expected = walk(domain, *dense.colReader, false);
    EXPECT_EQ(expected, walk(domain, *dense.colReader, true));
  }
  auto expected = walk(nullptr, *sparse.colReader, false);
  EXPECT_EQ(expected, walk(nullptr, *sparse.colReader, true));

  ArrDocSet array(std::vector<int32_t>{0, 127, 4096, N - 1});
  EXPECT_EQ(walk(&array, *dense.colReader, false), walk(&array, *dense.colReader, true));
  EXPECT_EQ(walk(&half, *sparse.colReader, false), walk(&half, *sparse.colReader, true));
}

TEST_F(IntColTest, arrayValuesSpanBatchBoundaries) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("values_is");
  field.type = api::FieldDef::FieldClass::INT;
  field.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(helper.collection());

  // An unsorted array with equal values straddling both batch boundaries.
  std::vector<int64_t> expected;
  for (int i = 0; i < 2053; ++i) expected.push_back(((i + 1) / 2) * 17 % 61);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "values_is", expected), flatdoc("id", "b")},
                              UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  auto& postings = segment.postingsReader();
  IntColReader col(postings, *postings.fieldInfo("values_is"));

  ArrDocSet both(std::vector<int32_t>{0, 1});
  for (DocSet* domain : std::initializer_list<DocSet*>{nullptr, &both}) {
    int64_t missing = 0;
    std::vector<size_t> sizes;
    std::vector<int64_t> values;
    forEachIntColBatch(domain, col, segment.maxDoc(), missing, [&](std::span<const int64_t> batch) {
      sizes.push_back(batch.size());
      values.insert(values.end(), batch.begin(), batch.end());
    });
    EXPECT_EQ((std::vector<size_t>{1024, 1024, 5}), sizes);
    EXPECT_EQ(expected, values);
    EXPECT_EQ(1, missing);
  }
}
