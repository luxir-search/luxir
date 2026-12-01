// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/OperationReadScope.h"
#include "luxir/index/Inverter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/PostingsReader.h"
#include "gtest/gtest.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"
#include <format>
#include <numeric>
#include <random>
#include <vector>

#include "luxir/index/IntColWriter.h"
#include "luxir/util/NumericUtils.h"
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

// The persisted value sketch against the sorted values: ranks strictly
// increase from 0 to n - 1 and values never decrease; within SKETCH_TAIL of
// either end every point holds its rank's exact value, every rank within
// SKETCH_DENSE of an end is kept, and kept ranks are spaced at most 1/32 of
// their distance from the end. Returns the sorted values.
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
      // Spacing within a tail (the bulk's sampled ranks are estimates).
      int64_t fromEnd = std::min(q.rank, n - 1 - p.rank);
      if (p.rank < kTail || q.rank >= n - kTail) {
        EXPECT_LE(p.rank - q.rank, std::max<int64_t>(1, fromEnd / 32))
            << "i=" << i;
      }
    }
    if (p.rank < kTail || p.rank >= n - kTail) {
      EXPECT_EQ(sorted[(size_t)p.rank], p.value) << "rank=" << p.rank;
    }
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
    IntColReader reader(input.ptr(data.columnLoc),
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
  IntColReader reader(input.ptr(data.columnLoc),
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

// Merges rewrite columns through the writer, so a merged column carries
// orders over its merged leaves, not either input's.
TEST_F(IntColTest, leafVisitOrdersAfterMerge) {
  TestIndex testIndex;
  TestField f(testIndex, "foo_i");
  for (int32_t seg = 0; seg < 2; seg++) {
    f.startIndexing();
    for (int32_t doc = 0; doc < 3000 + 700 * seg; doc++) {
      f.add(doc, (int64_t)(((uint32_t)(doc + 5000 * seg) * 2654435761u)
                           % 100000));
    }
    testIndex.flush();
  }
  testIndex.iw->mergeSegments();
  f.startReading();
  ASSERT_TRUE(f.nextSegment());
  ASSERT_EQ(1, testIndex.reader->segments().size());
  ASSERT_EQ(6700, f.colReader->numValues());
  expectLeafVisitOrders(*f.colReader);
  std::vector<int64_t> merged;
  IntColReader::SparseValues values(*f.colReader);
  for (int64_t rank = 0; rank < 6700; rank++) {
    merged.push_back(values.valueAt(rank));
  }
  expectValueSketch(*f.colReader, merged);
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
    IntColReader reader(input.ptr(data.columnLoc),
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
      return fromEnd < (double)kTail ? std::max(1.0, fromEnd / 32) + 1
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
    EXPECT_EQ(10, sketch.size());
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

  // Rising and falling streams fill the high or the low tail on every
  // value; the selection trims keep them exact.
  std::vector<int64_t> falling(ramp.rbegin(), ramp.rend());
  check(falling, none);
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

// Leaf summaries against a fold of the decoded values in rank order: leaves
// answered from their sum and zone, and leaves that must decode (an INT leaf
// spanning the whole int64 range, float leaves with NaN, +Inf, or a zero
// extreme whose sign the zone cannot settle). Visit orders and the sketch
// after the sums still read their own bytes.
TEST_F(IntColTest, leafSumsMatchValues) {
  constexpr int64_t kLeaf = NumColumnFormat::LEAF_ZONE_SIZE;
  constexpr int64_t kValues = 2 * IntColReader::BLOCK_SIZE + 300;
  std::mt19937_64 random(7);
  auto check = [&](LeafSumKind kind, const std::vector<int64_t>& values) {
    RAMDir dir;
    auto file = dir.createFile("numeric");
    OutputStream out(file.get());
    IntColWriter writer(out, true, kind);
    for (int64_t value : values) writer.addInt64(value);
    auto data = writer.finish();
    out.close();
    dir.finishFile(*file);
    auto in = dir.openFile("numeric");
    OperationReadScope holdReads;
    auto hold = holdReads.scope.pin(ReadPart(*in, 0, in->size(), PartKind::COLUMN).whole());
    InputStream input(hold.data(), hold.data() + hold.size());
    IntColReader reader(input.ptr(data.columnLoc),
                        std::span(input.ptr(data.columnLoc + data.columnMetaOff), data.indexBytes),
                        data.numValues, kind);
    ASSERT_TRUE(reader.leafMeta().hasLeafSums());
    expectLeafVisitOrders(reader);
    expectValueSketch(reader, values);
    bool floating = kind != LeafSumKind::INT;
    auto expectRange = [&](int64_t leafBegin, int64_t leafEnd) {
      SCOPED_TRACE(std::format("leaves [{}, {})", leafBegin, leafEnd));
      NumColumnSummary expected;
      for (int64_t rank = leafBegin * kLeaf; rank < std::min(leafEnd * kLeaf, kValues); rank++) {
        int64_t raw = values[(size_t)rank];
        if (!floating) {
          expected.intSum += raw;
          expected.intMin = expected.count ? std::min(expected.intMin, raw) : raw;
          expected.intMax = expected.count ? std::max(expected.intMax, raw) : raw;
          expected.count++;
          continue;
        }
        double value = NumColumnFormat::floatingValue(kind, raw);
        if (std::isnan(value)) continue;
        expected.doubleSum += value;
        expected.nonFinite = expected.nonFinite || !std::isfinite(expected.doubleSum);
        expected.doubleMin = expected.count ? std::min(expected.doubleMin, value) : value;
        expected.doubleMax = expected.count ? std::max(expected.doubleMax, value) : value;
        expected.count++;
      }
      NumColumnSummary actual = reader.summarizeLeaves(leafBegin, leafEnd);
      EXPECT_EQ(expected.count, actual.count);
      if (!floating) {
        EXPECT_TRUE(expected.intSum == actual.intSum);
        EXPECT_EQ(expected.intMin, actual.intMin);
        EXPECT_EQ(expected.intMax, actual.intMax);
        return;
      }
      EXPECT_EQ(expected.nonFinite, actual.nonFinite);
      if (!expected.nonFinite) {
        EXPECT_NEAR(expected.doubleSum, actual.doubleSum, std::abs(expected.doubleSum) * 1e-12);
      }
      EXPECT_EQ(std::bit_cast<uint64_t>(expected.doubleMin), std::bit_cast<uint64_t>(actual.doubleMin));
      EXPECT_EQ(std::bit_cast<uint64_t>(expected.doubleMax), std::bit_cast<uint64_t>(actual.doubleMax));
    };
    int64_t leaves = reader.numLeafZones();
    ASSERT_EQ((kValues + kLeaf - 1) / kLeaf, leaves);
    for (int64_t leaf = 0; leaf < leaves; leaf++) expectRange(leaf, leaf + 1);
    expectRange(0, leaves);
    expectRange(2, leaves);
    expectRange(0, 0);
  };

  std::vector<int64_t> ints((size_t)kValues);
  for (auto& value : ints) value = (int64_t)(random() % 2000001) - 1000000;
  // A leaf of INT64_MAX wraps its stored sum; a leaf mixing both int64
  // extremes cannot be reconstructed and decodes.
  std::fill(ints.begin() + 2 * kLeaf, ints.begin() + 3 * kLeaf, INT64_MAX);
  for (int64_t i = 3 * kLeaf; i < 4 * kLeaf; i++) ints[(size_t)i] = i % 2 ? INT64_MIN : INT64_MAX;
  ints[(size_t)(4 * kLeaf)] = INT64_MIN;
  check(LeafSumKind::INT, ints);

  std::uniform_real_distribution<double> uniform(-1e6, 1e6);
  std::vector<double> doubles((size_t)kValues);
  for (auto& value : doubles) value = uniform(random);
  doubles[(size_t)(kLeaf + 7)] = std::numeric_limits<double>::quiet_NaN();
  doubles[(size_t)(2 * kLeaf + 9)] = std::numeric_limits<double>::infinity();
  // Zero extremes: a leaf whose min is -0.0 after a 0.0, and one at or below
  // zero whose max is 0.0 after a -0.0.
  for (int64_t i = 3 * kLeaf; i < 4 * kLeaf; i++) doubles[(size_t)i] = (double)(i % 5 + 1);
  doubles[(size_t)(3 * kLeaf)] = 0.0;
  doubles[(size_t)(3 * kLeaf + 1)] = -0.0;
  for (int64_t i = 4 * kLeaf; i < 5 * kLeaf; i++) doubles[(size_t)i] = -(double)(i % 5 + 1);
  doubles[(size_t)(4 * kLeaf)] = -0.0;
  doubles[(size_t)(4 * kLeaf + 1)] = 0.0;
  std::vector<int64_t> encoded;
  for (double value : doubles) encoded.push_back(doubleToSortableInt64(value));
  check(LeafSumKind::FLOAT64, encoded);
  encoded.clear();
  for (double value : doubles) encoded.push_back(floatToSortableInt32((float)value));
  check(LeafSumKind::FLOAT32, encoded);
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
