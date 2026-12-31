// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/OperationReadScope.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/index/PointsWriter.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/store/Directory.h"
#include "luxir/util/NumericUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Point = PointsReader::Point;

template <class T>
T load(const char* ptr) {
  T value;
  memcpy(&value, ptr, sizeof(value));
  return value;
}

template <class Callback>
void withPointsOptions(std::span<const Point> expected,
                       PointsWriter::Options options, Callback&& callback) {
  RAMDir dir;
  auto file = dir.createFile("points");
  OutputStream out(file.get());
  out.writeBytes("pre");
  PointsWriter writer(out, options);
  for (const auto& point : expected) writer.addPoint(point.value, point.docid);
  auto data = writer.finish();
  out.close();
  dir.finishFile(*file);

  auto inputFile = dir.openFile("points");
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*inputFile, 0, inputFile->size(), PartKind::POINTS).whole());
  InputStream input = InputStream(hold.data(), hold.data() + hold.size());
  PointsReader reader(input, data.pointsStart, data.pointsMetaOff, data.directoryBytes);
  reader.validate();
  EXPECT_EQ(expected.size(), reader.pointCount());
  EXPECT_EQ(std::vector<Point>(expected.begin(), expected.end()), reader.readAll());
  callback(reader, data, input);
}

template <class Callback>
void withPoints(std::span<const Point> expected, uint16_t maxPointsPerLeaf,
                Callback&& callback) {
  withPointsOptions(
      expected, {.maxPointsPerLeaf = maxPointsPerLeaf},
      std::forward<Callback>(callback));
}

void expectRoundTrip(std::span<const Point> expected, uint16_t maxPointsPerLeaf) {
  withPoints(expected, maxPointsPerLeaf, [](const PointsReader&, const PointsWriter::Data&,
                                            const InputStream&) {});
}

std::vector<int32_t> emitOrdinals(const PointsReader& reader,
                                  uint64_t begin, uint64_t end) {
  std::vector<int32_t> docs;
  std::vector<uint32_t> scratch(reader.maxPointsPerLeaf());
  reader.emitOrdinalRange(begin, end, scratch,
      [&docs](int32_t doc) { docs.push_back(doc); },
      [&docs](int32_t runBegin, int32_t runEnd) {
        for (int32_t doc = runBegin; doc < runEnd; doc++) docs.push_back(doc);
      },
      [&docs](int32_t wordIndex, uint64_t word) {
        while (word != 0) {
          int32_t bit = (int32_t)std::countr_zero(word);
          docs.push_back(wordIndex * 64 + bit);
          word &= word - 1;
        }
      });
  return docs;
}

std::vector<Point> pointsFromColumn(PostingsReader& postingsReader,
                                    const DecodedFieldRecord& fieldInfo) {
  IntColReader column(postingsReader, fieldInfo);
  IntColReader::Iterator docs(column);
  std::vector<Point> points;
  for (int32_t docid = docs.next(); docid != IntColReader::ENDDOC; docid = docs.next()) {
    if (!column.multiValued()) {
      points.push_back({docs.value(), docid});
      continue;
    }
    auto [start, end] = column.getStartEndValueRank(docs.rank());
    for (int64_t rank = start; rank < end; rank++) {
      points.push_back({docs.values().valueAt(rank), docid});
    }
  }
  std::sort(points.begin(), points.end(), [](const Point& lhs, const Point& rhs) {
    return lhs.value < rhs.value || (lhs.value == rhs.value && lhs.docid < rhs.docid);
  });
  return points;
}

const DecodedFieldRecord& readFieldInfo(PostingsReader& postingsReader, std::string_view field) {
  const auto* info = postingsReader.fieldInfo(field);
  if (!info) throw std::runtime_error("missing test field");
  return *info;
}

} // namespace

class PointsIndexTest : public LuxirTest {};

TEST_F(PointsIndexTest, leafBoundariesAndDirectory) {
  std::vector<Point> points = {
    {-5, 0}, {1, 1}, {7, 2}, {7, 3}, {7, 4}, {9, 8}, {12, 9}
  };
  withPoints(points, 3, [&](const PointsReader& reader, const PointsWriter::Data& data,
                            const InputStream& input) {
    ASSERT_EQ(3u, reader.leafCount());
    EXPECT_EQ(PointsWriter::FLAG_LEAF_MAX, reader.flags());
    EXPECT_EQ(3, reader.maxPointsPerLeaf());
    EXPECT_EQ(3, reader.leafInfo(0).count);
    EXPECT_EQ(3, reader.leafInfo(1).count);
    EXPECT_EQ(1, reader.leafInfo(2).count);
    EXPECT_EQ(-5, reader.leafMin(0));
    EXPECT_EQ(7, reader.leafMax(0));
    EXPECT_EQ(7, reader.leafMin(1));
    EXPECT_EQ(9, reader.leafMax(1));
    EXPECT_EQ(12, reader.leafMin(2));
    EXPECT_EQ(12, reader.leafMax(2));
    EXPECT_EQ((uint64_t)data.pointsMetaOff, reader.leafFP(reader.leafCount()));

    // Leaf 0: docBase 0, residuals 0, 1, 2 at gcd 6 (deltas 0, 1, 1).
    const char* leaf = input.ptr((int64_t)data.pointsStart);
    EXPECT_EQ(PointsWriter::DOC_CONTIG, reader.leafInfo(0).docCodec);
    EXPECT_EQ(0u, load<uint32_t>(leaf + 0));
    EXPECT_EQ(1 | PointsWriter::VALUE_GCD, (uint8_t)leaf[4]);
    EXPECT_EQ(6u, load<uint64_t>(leaf + 5));
    EXPECT_EQ(13u, reader.leafInfo(0).headerBytes);
    EXPECT_EQ(1, reader.leafInfo(0).valueFormat);
    // The single-point tail leaf is a bare 5-byte header (CONTIG docids,
    // zero-width values) padded so the directory starts aligned.
    const char* tail = leaf + reader.leafFP(2);
    EXPECT_EQ(9u, load<uint32_t>(tail));
    EXPECT_EQ(0, (uint8_t)tail[4]);
    EXPECT_EQ(PointsWriter::LEAF_HEADER_MIN_SIZE, reader.leafInfo(2).headerBytes);
    EXPECT_EQ(0u, reader.leafInfo(2).valueBytes());
    EXPECT_EQ(0u, (data.pointsStart + data.pointsMetaOff) % MAX_ALIGN);

    const char* meta = input.ptr((int64_t)(data.pointsStart + data.pointsMetaOff));
    EXPECT_EQ(PointsWriter::MAGIC, load<uint32_t>(meta + 0));
    EXPECT_EQ(PointsWriter::VERSION, load<uint16_t>(meta + 4));
    EXPECT_EQ(PointsWriter::FORMAT_KIND, (uint8_t)meta[6]);
    EXPECT_EQ(0x11, (uint8_t)meta[7]);
    EXPECT_EQ(PointsWriter::FLAG_LEAF_MAX, load<uint32_t>(meta + 8));
    EXPECT_EQ(3u, load<uint32_t>(meta + 12));
    EXPECT_EQ(3, load<uint16_t>(meta + 16));
    EXPECT_EQ(0x1111, load<uint16_t>(meta + 18));
    EXPECT_EQ(points.size(), load<uint64_t>(meta + 20));
    uint64_t headerEnd = data.pointsStart + data.pointsMetaOff
                       + PointsWriter::FIXED_HEADER_SIZE;
    uint64_t directoryStart = (headerEnd + 7) & ~(uint64_t)7;
    EXPECT_EQ(0u, directoryStart % 8);
    for (uint64_t off = headerEnd; off < directoryStart; off++) {
      EXPECT_EQ(0x11, (uint8_t)*input.ptr((int64_t)off));
    }
  });

  std::vector<Point> singleLeaf = {{4, 7}, {4, 8}, {11, 10}};
  withPoints(singleLeaf, PointsWriter::DEFAULT_MAX_POINTS_PER_LEAF,
             [](const PointsReader& reader, const PointsWriter::Data&, const InputStream&) {
    EXPECT_EQ(1u, reader.leafCount());
  });
}

TEST_F(PointsIndexTest, ordinalOfFirstAtLeast) {
  std::vector<Point> points = {
    {-5000, 0}, {-1000, 1}, {0, 2}, {0, 3}, {1000, 4}, {3000, 5}, {7000, 6}
  };
  withPoints(points, 3, [](const PointsReader& reader,
                            const PointsWriter::Data&, const InputStream&) {
    std::vector<uint32_t> residuals(reader.maxPointsPerLeaf());
    std::vector<int64_t> raw(reader.maxPointsPerLeaf());
    auto ordinal = [&](int64_t value) {
      return reader.ordinalOfFirstAtLeast(value, residuals, raw);
    };
    EXPECT_EQ(0u, ordinal(std::numeric_limits<int64_t>::min()));
    EXPECT_EQ(0u, ordinal(-5000));
    EXPECT_EQ(1u, ordinal(-4999));
    EXPECT_EQ(2u, ordinal(-999));
    EXPECT_EQ(2u, ordinal(0));
    EXPECT_EQ(4u, ordinal(1));
    EXPECT_EQ(6u, ordinal(7000));
    EXPECT_EQ(reader.pointCount(), ordinal(7001));
    EXPECT_EQ(reader.pointCount(), ordinal(std::numeric_limits<int64_t>::max()));
  });
}

// The least and greatest value of a range, whose ends fall on values, between
// them, between leaves and past either end.
TEST_F(PointsIndexTest, extremesInRange) {
  constexpr int64_t min = std::numeric_limits<int64_t>::min(), max = std::numeric_limits<int64_t>::max();
  std::vector<Point> points;
  for (int i = 0; i < 40; i++) points.push_back({i / 3 * 10, i});
  points.push_back({max, 40});
  withPoints(points, 4, [&](const PointsReader& reader, const PointsWriter::Data&, const InputStream&) {
    std::vector<uint32_t> residuals(reader.maxPointsPerLeaf());
    std::vector<int64_t> raw(reader.maxPointsPerLeaf());
    auto check = [&](int64_t lo, int64_t hi) {
      std::optional<std::pair<int64_t, int64_t>> expected;
      for (const Point& p : points) {
        if (p.value < lo || p.value > hi) continue;
        if (!expected) expected.emplace(p.value, p.value);
        expected->second = p.value;
      }
      auto found = reader.extremesIn({lo, hi}, residuals, raw);
      ASSERT_EQ(expected.has_value(), found.has_value()) << lo << " " << hi;
      if (!found) return;
      EXPECT_EQ(*expected, (std::pair{found->lo, found->hi})) << lo << " " << hi;
    };
    for (int64_t lo = -12; lo < 145; lo++) {
      for (int64_t hi = lo; hi < 145; hi++) check(lo, hi);
      check(lo, max);
      check(min, lo);
    }
    check(min, max);
    check(max, max);
  });
}

// A cursor over ascending edges, several to a leaf or skipping leaves, counts
// the points of a value range that lie before each edge.
TEST_F(PointsIndexTest, ordinalCursorClipsAscendingEdges) {
  constexpr int64_t min = std::numeric_limits<int64_t>::min(), max = std::numeric_limits<int64_t>::max();
  std::vector<Point> points;
  for (int i = 0; i < 40; i++) points.push_back({i / 3 * 10, i});
  points.push_back({max, 40});
  std::vector<int64_t> dense{min, max}, sparse{min, -1, 0, 0, 55, 121, max};
  for (int64_t edge = -5; edge < 140; edge++) dense.push_back(edge);
  std::ranges::sort(dense);
  using Range = PointsReader::ValueRange;
  withPoints(points, 4, [&](const PointsReader& reader, const PointsWriter::Data&, const InputStream&) {
    std::vector<uint32_t> residuals(reader.maxPointsPerLeaf());
    std::vector<int64_t> raw(reader.maxPointsPerLeaf());
    for (Range range : {Range{min, max}, Range{0, 130}, Range{25, 90}, Range{30, 30}, Range{31, 39},
                        Range{-9, -1}, Range{100, max}, Range{200, 300}}) {
      for (const auto& edges : {dense, sparse}) {
        PointsReader::OrdinalCursor cursor(reader, &range, residuals, raw);
        PointsReader::OrdinalCursor whole(reader, nullptr, residuals, raw);
        std::vector<uint64_t> clipped;
        for (int64_t edge : edges) clipped.push_back(cursor.next(edge));
        for (size_t i = 0; i < edges.size(); i++) {
          auto before = [&](const Point& p) { return p.value < edges[i]; };
          auto inside = [&](const Point& p) { return p.value >= range.lo && p.value <= range.hi; };
          EXPECT_EQ(std::ranges::count_if(points, [&](const Point& p) { return inside(p) && before(p); }),
                    (int64_t)(clipped[i] - clipped[0])) << range.lo << " " << range.hi << " " << edges[i];
          EXPECT_EQ((uint64_t)std::ranges::count_if(points, before), whole.next(edges[i])) << edges[i];
        }
        EXPECT_EQ((uint64_t)std::ranges::count_if(points,
            [&](const Point& p) { return p.value >= range.lo && p.value <= range.hi; }), cursor.count());
      }
    }
  });
}

TEST_F(PointsIndexTest, valueEncodingExtremes) {
  const int64_t i64min = std::numeric_limits<int64_t>::min();
  const int64_t i64max = std::numeric_limits<int64_t>::max();

  std::vector<Point> gcd63 = {{i64min, 0}, {0, 1}};
  withPoints(gcd63, 2, [](const PointsReader& reader, const PointsWriter::Data&,
                          const InputStream&) {
    EXPECT_EQ((uint64_t)1 << 63, reader.leafInfo(0).valueGcd);
    EXPECT_EQ(1, reader.leafInfo(0).valueFormat);
  });

  std::vector<Point> gcdMax = {{i64min, 0}, {i64max, 1}};
  withPoints(gcdMax, 2, [](const PointsReader& reader, const PointsWriter::Data&,
                           const InputStream&) {
    EXPECT_EQ(std::numeric_limits<uint64_t>::max(), reader.leafInfo(0).valueGcd);
    EXPECT_EQ(1, reader.leafInfo(0).valueFormat);
  });

  std::vector<Point> raw = {{i64min, 4}, {i64min + 1, 1}, {i64max, 2}};
  withPoints(raw, 3, [](const PointsReader& reader, const PointsWriter::Data&,
                        const InputStream&) {
    EXPECT_GT(reader.leafInfo(0).valueFormat, 32);
  });

  std::vector<int64_t> rawDoubleBits = {i64min, i64min + 1, i64max - 1, i64max};
  std::vector<Point> sortablePatterns;
  for (size_t i = 0; i < rawDoubleBits.size(); i++) {
    sortablePatterns.push_back({sortableDoubleBits(rawDoubleBits[i]), (int32_t)i});
  }
  std::sort(sortablePatterns.begin(), sortablePatterns.end(), [](const Point& lhs, const Point& rhs) {
    return lhs.value < rhs.value || (lhs.value == rhs.value && lhs.docid < rhs.docid);
  });
  expectRoundTrip(sortablePatterns, 3);
}

// Sorted (value, docid) points with docids in ingest order.
static std::vector<Point> sortedPoints(std::vector<int64_t> values) {
  std::vector<Point> points;
  for (size_t i = 0; i < values.size(); i++) points.push_back({values[i], (int32_t)i});
  std::sort(points.begin(), points.end(), [](const Point& lhs, const Point& rhs) {
    return lhs.value < rhs.value || (lhs.value == rhs.value && lhs.docid < rhs.docid);
  });
  return points;
}

// Leaf values are deltas of (value - leafMin) / gcd. Each case round-trips
// through validate() and readAll(), and value lookups match an oracle.
TEST_F(PointsIndexTest, deltaValueEncoding) {
  const int64_t i64min = std::numeric_limits<int64_t>::min();
  const int64_t i64max = std::numeric_limits<int64_t>::max();
  auto check = [](const std::vector<Point>& points, uint16_t leafSize, auto&& leafCheck) {
    withPoints(points, leafSize, [&](const PointsReader& reader, const PointsWriter::Data&,
                                     const InputStream&) {
      std::vector<uint32_t> residuals(reader.maxPointsPerLeaf());
      std::vector<int64_t> raw(reader.maxPointsPerLeaf());
      for (const auto& point : points) {
        for (int64_t probe : {point.value, point.value == i64max ? i64max : point.value + 1}) {
          auto expected = std::lower_bound(points.begin(), points.end(), probe,
              [](const Point& p, int64_t v) { return p.value < v; }) - points.begin();
          EXPECT_EQ((uint64_t)expected, reader.ordinalOfFirstAtLeast(probe, residuals, raw)) << probe;
        }
      }
      leafCheck(reader);
    });
  };

  // Deltas just over 32 bits, across FOR block boundaries and a tail leaf.
  std::vector<int64_t> wide = {0};
  for (int64_t i = 1; i < 300; i++) wide.push_back(wide.back() + ((int64_t)1 << 32) + i);
  for (uint16_t leafSize : {(uint16_t)512, (uint16_t)128}) {
    check(sortedPoints(wide), leafSize, [](const PointsReader& reader) {
      EXPECT_EQ(33, reader.leafInfo(0).valueFormat);
      EXPECT_EQ(1u, reader.leafInfo(0).valueGcd);
    });
  }

  // A residual range above 32 bits whose deltas fit in 32.
  std::vector<int64_t> spread;
  for (int64_t i = 0; i < 600; i++) spread.push_back(i * 3'000'000'000LL + i % 7);
  check(sortedPoints(spread), 512, [](const PointsReader& reader) {
    EXPECT_GT((uint64_t)(reader.leafMax(0) - reader.leafMin(0)), (uint64_t)UINT32_MAX);
    EXPECT_EQ(32, reader.leafInfo(0).valueFormat);
    EXPECT_EQ(600u - 512u, reader.leafInfo(1).count);
  });

  // The full int64 span is one 64-bit delta.
  check(sortedPoints({i64min, i64min + 1, i64max - 1, i64max}), 4, [](const PointsReader& reader) {
    EXPECT_EQ(64, reader.leafInfo(0).valueFormat);
  });

  // gcd and deltas compose: 1000 * i^2 stores deltas 2i - 1 at gcd 1000.
  std::vector<int64_t> squares;
  for (int64_t i = 0; i < 200; i++) squares.push_back(-5'000'000 + 1000 * i * i);
  check(sortedPoints(squares), 512, [](const PointsReader& reader) {
    EXPECT_EQ(1000u, reader.leafInfo(0).valueGcd);
    EXPECT_EQ(std::bit_width((uint64_t)(2 * 199 - 1)), reader.leafInfo(0).valueFormat);
  });

  // Equal values store no value payload: a leaf is a bare header.
  check(sortedPoints(std::vector<int64_t>(1000, 42)), 512, [](const PointsReader& reader) {
    EXPECT_EQ(0, reader.leafInfo(0).valueFormat);
    EXPECT_EQ(1u, reader.leafInfo(0).valueGcd);
    EXPECT_EQ(PointsWriter::LEAF_HEADER_MIN_SIZE, reader.leafFP(1) - reader.leafFP(0));
  });

  check(sortedPoints({i64min}), 512, [](const PointsReader& reader) {
    EXPECT_EQ(PointsWriter::LEAF_HEADER_MIN_SIZE, reader.leafInfo(0).headerBytes);
    EXPECT_EQ(0u, reader.leafInfo(0).valueBytes());
  });
}

TEST_F(PointsIndexTest, docidCodecSelection) {
  std::vector<Point> points = {
    {1000, 3}, {2000, 4}, {3000, 5},
    {4000, 3}, {5000, 3}, {6000, 5},
    {7000, 5}, {8000, 9}, {9000, 17},
    {10'000, 63}, {11'000, 64}, {12'000, 65},
    {13'000, 0}, {14'000, std::numeric_limits<int32_t>::max()}
  };
  withPoints(points, 3, [](const PointsReader& reader, const PointsWriter::Data& data,
                           const InputStream& input) {
    EXPECT_EQ(PointsWriter::DOC_CONTIG, reader.leafInfo(0).docCodec);
    EXPECT_EQ(0, reader.leafInfo(0).docBytes);
    EXPECT_EQ(PointsWriter::DOC_FOR, reader.leafInfo(1).docCodec);
    EXPECT_EQ(2, reader.leafInfo(1).docBits);
    EXPECT_EQ(PointsWriter::DOC_BITSET, reader.leafInfo(2).docCodec);
    EXPECT_EQ(0, reader.leafInfo(2).docBits);
    EXPECT_EQ(8, reader.leafInfo(2).docBytes);
    EXPECT_EQ(PointsWriter::DOC_CONTIG, reader.leafInfo(3).docCodec);
    EXPECT_EQ(PointsWriter::DOC_FOR, reader.leafInfo(4).docCodec);
    EXPECT_EQ(31, reader.leafInfo(4).docBits);
    EXPECT_EQ((3u << 2) | PointsWriter::DOC_CONTIG, reader.leafEncoding(0));
    EXPECT_EQ((2u << 2) | PointsWriter::DOC_FOR, reader.leafEncoding(1));
    EXPECT_EQ((1u << 2) | PointsWriter::DOC_BITSET, reader.leafEncoding(2));
    EXPECT_EQ((63u << 2) | PointsWriter::DOC_CONTIG, reader.leafEncoding(3));
    EXPECT_EQ((31u << 2) | PointsWriter::DOC_FOR, reader.leafEncoding(4));
    EXPECT_EQ(input.size() - data.pointsStart, reader.sizeInBytes());

    auto work = reader.emissionWork(1, 8);
    EXPECT_EQ(3, work.leaves);
    EXPECT_EQ(6, work.decodedBits);
    EXPECT_EQ(3, work.scattered);
    EXPECT_EQ(3, work.bitsetWords);
    EXPECT_EQ(1, work.runWords);
    EXPECT_EQ(2, work.selects);
    work = reader.emissionWork(4, 5);
    EXPECT_EQ(6, work.decodedBits); // One ordinal still decodes three 2-bit values.
    EXPECT_EQ(1, work.scattered);
    work = reader.emissionWork(13, 14);
    EXPECT_EQ(62, work.decodedBits); // The final, short leaf has two values.
    EXPECT_EQ(1, work.scattered);
    EXPECT_EQ(0, reader.emissionWork(5, 5).leaves);
    EXPECT_THROW(reader.emissionWork(0, 15), std::out_of_range);

    auto totals = [](const PointsReader::EmissionWork& value) {
      return std::tuple(value.leaves, value.decodedBits, value.scattered,
                        value.bitsetWords, value.runWords, value.selects);
    };
    EXPECT_EQ(std::make_tuple(5, 68, 5, 1, 3, 0), totals(reader.emissionWork(0, 14)));
    // The single-leaf path retains the original boundary accounting. Compare
    // every range, including all three codecs in the full-leaf interior loop.
    for (uint64_t begin = 0; begin <= reader.pointCount(); begin++) {
      for (uint64_t end = begin; end <= reader.pointCount(); end++) {
        PointsReader::EmissionWork slow;
        for (uint64_t cursor = begin; cursor < end;) {
          uint64_t next = std::min(end, reader.leafOrdinalEnd((uint32_t)(cursor / 3)));
          slow += reader.emissionWork(cursor, next);
          cursor = next;
        }
        EXPECT_EQ(totals(slow), totals(reader.emissionWork(begin, end))) << begin << ":" << end;
      }
    }

    std::vector<char> old(input.ptr(0), input.ptr(0) + input.size());
    uint16_t version = 1;
    memcpy(old.data() + data.pointsStart + data.pointsMetaOff + 4, &version, sizeof(version));
    InputStream oldInput(old.data(), old.data() + old.size());
    EXPECT_THROW(PointsReader(oldInput, data.pointsStart, data.pointsMetaOff, data.directoryBytes), std::runtime_error);
  });

  std::vector<Point> sameDocDuplicates = {{9, 17}, {9, 17}};
  withPoints(sameDocDuplicates, 2, [](const PointsReader& reader, const PointsWriter::Data&,
                                      const InputStream&) {
    EXPECT_EQ(PointsWriter::DOC_FOR, reader.leafInfo(0).docCodec);
    EXPECT_EQ(0, reader.leafInfo(0).docBits);
    EXPECT_EQ(0, reader.leafInfo(0).docBytes);
  });
}

TEST_F(PointsIndexTest, bitsetOrdinalWindowsAndOptions) {
  std::vector<Point> points;
  for (int32_t doc = 5; doc <= 150; doc++) {
    if (doc % 3 != 0 || doc == 63 || doc == 64
        || doc == 127 || doc == 128) {
      points.push_back({(int64_t)points.size() * 1000, doc});
    }
  }

  withPointsOptions(points, {.maxPointsPerLeaf = 64},
      [&](const PointsReader& reader, const PointsWriter::Data&,
          const InputStream&) {
    ASSERT_EQ(2u, reader.leafCount());
    EXPECT_EQ(PointsWriter::DOC_BITSET, reader.leafInfo(0).docCodec);
    EXPECT_EQ(PointsWriter::DOC_BITSET, reader.leafInfo(1).docCodec);
    EXPECT_GT(reader.leafInfo(0).valueGcd, 1);
    EXPECT_EQ(5u, reader.leafInfo(0).docBase);

    auto expectRange = [&](uint64_t begin, uint64_t end) {
      std::vector<int32_t> expected;
      for (uint64_t i = begin; i < end; i++) {
        expected.push_back(points[(size_t)i].docid);
      }
      EXPECT_EQ(expected, emitOrdinals(reader, begin, end));
    };
    expectRange(0, points.size());
    expectRange(7, points.size() - 7);
    expectRange(60, 68);

    auto ordinal = [&](int32_t doc) {
      return (uint64_t)(std::find_if(points.begin(), points.end(),
          [doc](const Point& point) { return point.docid == doc; })
          - points.begin());
    };
    expectRange(ordinal(64), ordinal(127));
    expectRange(ordinal(63), ordinal(128) + 1);
  });

  withPointsOptions(points,
      {.maxPointsPerLeaf = 128, .valueGcd = false},
      [](const PointsReader& reader, const PointsWriter::Data&,
         const InputStream&) {
    EXPECT_EQ(1u, reader.leafInfo(0).valueGcd);
    EXPECT_EQ(PointsWriter::DOC_BITSET, reader.leafInfo(0).docCodec);
  });
  withPointsOptions(points,
      {.maxPointsPerLeaf = 128, .bitsetDocids = false},
      [](const PointsReader& reader, const PointsWriter::Data&,
         const InputStream&) {
    EXPECT_GT(reader.leafInfo(0).valueGcd, 1);
    EXPECT_EQ(PointsWriter::DOC_FOR, reader.leafInfo(0).docCodec);
  });
}

TEST_F(PointsIndexTest, emptyInputRejectedWithoutWriting) {
  RAMDir dir;
  auto file = dir.createFile("points");
  OutputStream out(file.get());
  out.writeBytes("prefix");
  size_t before = out.size();
  PointsWriter writer(out);
  EXPECT_THROW(writer.finish(), std::invalid_argument);
  EXPECT_EQ(before, out.size());
  out.close();
  dir.finishFile(*file);
}

TEST_F(PointsIndexTest, deepValidationIsExplicit) {
  std::vector<Point> expected = {{3, 0}, {7, 2}};
  withPoints(expected, 2, [](const PointsReader&, const PointsWriter::Data& data,
                             const InputStream& input) {
    const char* start = input.ptr(0);
    std::vector<char> corrupt(start, start + input.size());
    corrupt[data.pointsStart + 5] = 0;
    InputStream corruptInput(corrupt.data(), corrupt.data() + corrupt.size());

    PointsReader reader(corruptInput, data.pointsStart, data.pointsMetaOff, data.directoryBytes);
    EXPECT_THROW(reader.validate(), std::runtime_error);
  });
}

// Large equal-value runs at a scale where integer_sort actually radix
// partitions (small inputs fall back to comparison sort, which hides tie
// bugs): a naive single-pass spreadsort with a tie-refining comparator
// leaves equal-value docids scrambled once radix bits are exhausted.
TEST_F(PointsIndexTest, sortPointsKeepsDocidOrderInLongTieRuns) {
  constexpr size_t N = 200'000;
  struct TestPoint {
    int64_t value;
    int32_t docid;
  };
  std::vector<TestPoint> points(N);
  uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < N; i++) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    points[i] = {(int64_t)(state % 16) * 1'000'000'007LL, (int32_t)i};
  }
  auto reference = points;
  std::sort(reference.begin(), reference.end(),
            [](const TestPoint& a, const TestPoint& b) {
    return a.value < b.value || (a.value == b.value && a.docid < b.docid);
  });
  sortPointsByValueDocid(std::span<TestPoint>(points));
  for (size_t i = 0; i < N; i++) {
    ASSERT_EQ(points[i].value, reference[i].value) << i;
    ASSERT_EQ(points[i].docid, reference[i].docid) << i;
  }
}

TEST_F(PointsIndexTest, flushMatchesSingleAndMultiValuedColumns) {
  CollectionHelper helper;

  SchemaBuilder b;
  auto& single = b.field("range_single");
  single.type = api::FieldDef::FieldClass::INT;
  single.index = api::FieldDef::IndexMode::RANGE;
  auto& multi = b.field("range_multi");
  multi.type = api::FieldDef::FieldClass::INT;
  multi.index = api::FieldDef::IndexMode::RANGE;
  multi.multi = api::FieldDef::MultiMode::DEFAULT;
  b.set(helper.collection());

  std::vector<Doc> docs = {
    flatdoc("id_s", "a", "range_single", 30, "range_multi", vec_i(7, 7, 2)),
    flatdoc("id_s", "b"),
    flatdoc("id_s", "c", "range_single", -5, "range_multi", vec_i(9)),
    flatdoc("id_s", "d", "range_single", 30),
    flatdoc("id_s", "e", "range_multi", vec_i(-1, 2))
  };
  IndexResult result = helper.indexAll(docs, UpdateMessage::COMMIT);
  ASSERT_TRUE(result.success) << result.error_message;

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& postingsReader = reader->segments()[0].postingsReader();
  for (std::string_view field : {"range_single", "range_multi"}) {
    const auto& info = readFieldInfo(postingsReader, field);
    ASSERT_NE(nullptr, info.points());
    PointsReader points(postingsReader, info);
    points.validate();
    EXPECT_EQ(pointsFromColumn(postingsReader, info), points.readAll()) << field;
  }

}
