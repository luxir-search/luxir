// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "luxir/query/PointsMaterialize.h"
#include "luxir/reader/BKDReader.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/schema/FieldType.h"

namespace luxir {

// Consecutive (min, max) column values form one point. Point ranks count
// pairs independently of the physical column's value ranks.
// The accessors are always_inline for the reason given on GeoPointSource.
struct RangePointSource {
  using PointTraits = BKDInt64Traits;
  using Reader = BasicBKDReader<PointTraits>;

  // Geo box constants, unmeasured for this source's 16-byte points.
  static constexpr double BOX_MATCH_COST = 2.0;
  static constexpr double BOX_TEST_POINTS = luxir::BOX_TEST_POINTS;
  static constexpr double VERIFY_POINTS = PointsMaterialize::VERIFY_POINTS;
  static constexpr double CROSSING_POINTS = 2.0;

  static constexpr int64_t& sparseVerifyArms = SkipStats::rangeFieldSparseVerifyArms;
  static constexpr int64_t& bkdArms = SkipStats::rangeFieldBKDArms;
  static constexpr int64_t& scanArms = SkipStats::rangeFieldScanArms;

  static void checkField(const DecodedFieldRecord& info, std::string_view queryName) {
    if (info.type != FieldType::INTERVAL) {
      throw std::runtime_error(std::string(queryName) + " requires a range field");
    }
  }

  static IntColReader* openColumn(MemPool& pool, PostingsReader& postingsReader,
                                  const DecodedFieldRecord& info, std::string_view queryName) {
    checkField(info, queryName);
    auto* column = pool.make<IntColReader>(postingsReader, info);
    if (!column->multiValued() || column->numValues() % 2 != 0) {
      throw std::runtime_error(std::string(queryName) + ": malformed range column");
    }
    return column;
  }

  // A column leaf holds whole pairs, and min <= max in each, so its zone runs
  // from the lowest min to the highest max: a cell bound for both dimensions.
  static constexpr int32_t ZONE_POINTS = NumColumnFormat::LEAF_ZONE_SIZE / 2;
  static_assert(NumColumnFormat::LEAF_ZONE_SIZE % 2 == 0);

  static BKDRelation zoneRelation(const NumColumnFormat::LeafMeta& leaves, int64_t leaf, const auto& relation) {
    auto zone = leaves.leafZone(leaf);
    return relation.compare(zone.min, zone.max, zone.min, zone.max);
  }

  // An upper bound on the points in the leaves zoneRelation keeps, from the
  // leaf visit orders. It keeps a leaf when zone.min <= a and zone.max >= b.
  // With a >= b those leaves are the ones that meet [b, a], counted exactly.
  // Otherwise they contain [a, b], so they are among those that meet either end.
  static uint64_t zonePoints(const NumColumnFormat::LeafMeta& leaves, const auto& box) {
    int64_t a = std::min(box.hi[0], box.hi[1]);
    int64_t b = std::max(box.lo[0], box.lo[1]);
    int64_t outside = a >= b ? leaves.summarizeRange(b, a).outside
        : std::max(leaves.summarizeRange(a, a).outside, leaves.summarizeRange(b, b).outside);
    return (uint64_t)(leaves.numValues() - outside) / 2;
  }

  static uint64_t pointCount(const DecodedFieldRecord& info) {
    return (uint64_t)info.numValues / 2;
  }

  static uint64_t pointCount(const IntColReader& column) {
    return (uint64_t)column.numValues() / 2;
  }

  // Every populated document holds at least one pair. Equality of the total
  // value count to twice the document count therefore means one pair each.
  static bool onePointPerDoc(const DecodedFieldRecord& info) {
    return info.numValues == 2 * (int64_t)info.docsWithField;
  }

  static bool onePointPerDoc(const IntColReader& column) {
    return column.numValues() == 2 * (int64_t)column.docsWithField();
  }

  // Used when documents can hold multiple points.
  [[gnu::always_inline]] static std::pair<int64_t, int64_t> pointRanks(IntColReader& column, int32_t docRank) {
    auto [start, end] = column.getStartEndValueRank(docRank);
    return {start / 2, end / 2};
  }

  [[gnu::always_inline]] static std::pair<PointTraits::Scalar, PointTraits::Scalar> pointAt(
      auto& values, int64_t pointRank) {
    return {values.valueAt(pointRank * 2), values.valueAt(pointRank * 2 + 1)};
  }

  // The point of the iterator's document when it holds exactly one pair.
  [[gnu::always_inline]] static std::pair<PointTraits::Scalar, PointTraits::Scalar> docPoint(auto& iter) {
    return pointAt(iter.values(), iter.rank());
  }
};

} // namespace luxir
