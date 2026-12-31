// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/SegmentCore.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "PostingsReader.h"
#include "luxir/codec/Codec.h"
#include "luxir/index/BKDWriter.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/geo.h"

namespace luxir {

enum class BKDRelation : uint8_t { OUTSIDE, INSIDE, CROSSES };

struct BKDLongitudeRelation {
  bool inside;
  bool outside;
};

inline BKDLongitudeRelation compareBKDLongitudeInterval(
    int32_t intervalMin, int32_t intervalMax,
    int32_t cellMin, int32_t cellMax) {
  if (intervalMin <= intervalMax) {
    return {intervalMin <= cellMin && cellMax <= intervalMax,
            cellMax < intervalMin || intervalMax < cellMin};
  }
  bool insideUpper = intervalMin <= cellMin;
  bool insideLower = cellMax <= intervalMax;
  bool disjointUpper = cellMax < intervalMin;
  bool disjointLower = intervalMax < cellMin;
  return {insideUpper || insideLower, disjointUpper && disjointLower};
}

// One box matches() in the planner's point emissions (Query::Demand):
// GeoBM's box test takes 0.43-0.54 ns per point (release, 2026-11-03), and a
// forced BKD box emits a point in 0.69 ns (GeoPointSource.h, CROSSING_POINTS).
inline constexpr double BOX_TEST_POINTS = 0.7;

// What one point test costs beyond a box test, in point emissions: exact for
// a point beside the boundary, as in a crossing BKD leaf, and average over
// the relation's box. quoted says the price is measured, so a verifier may
// quote it to the planner.
struct BKDPointCost {
  double exact = 0.0;
  double average = 0.0;
  bool quoted = true;
};

// Inclusive encoded-space box. Reversed longitude bounds describe one
// wrapped interval and are evaluated as two arms inside one traversal.
struct BKDBoxRelation : geo::EncodedBox {
  BKDBoxRelation(int32_t latMin, int32_t latMax, int32_t lonMin,
                 int32_t lonMax)
      : geo::EncodedBox(geo::EncodedBox::fromEncoded(latMin, latMax, lonMin, lonMax)) {
    if (latMax < latMin) {
      throw std::invalid_argument("BKDBoxRelation: latitude bounds are reversed");
    }
  }

  BKDRelation compare(int32_t cellLatMin, int32_t cellLatMax,
                      int32_t cellLonMin, int32_t cellLonMax) const {
    if (cellLatMax < latMin || latMax < cellLatMin) {
      return BKDRelation::OUTSIDE;
    }
    bool latInside = latMin <= cellLatMin && cellLatMax <= latMax;

    BKDLongitudeRelation lon = compareBKDLongitudeInterval(
        lonMin, lonMax, cellLonMin, cellLonMax);
    if (lon.outside) return BKDRelation::OUTSIDE;
    return latInside && lon.inside
        ? BKDRelation::INSIDE : BKDRelation::CROSSES;
  }

  bool matches(int32_t lat, int32_t lon) const {
    return contains(lat, lon);
  }

  // The box test is the unit the other relations' tests are priced in.
  BKDPointCost pointCost() const { return {}; }
};

struct BKDDistanceRelation {
  double centerLat;
  double centerLon;
  double centerLatRadians;
  double centerLatCos;
  double radiusMeters;
  double sortKey;
  double axisLatitude;
  int32_t latMin;
  int32_t latMax;
  int32_t lonMin;
  int32_t lonMax;

private:
  static bool within90LonDegrees(double lon, double minLon, double maxLon) {
    if (maxLon <= lon - 180.0) {
      lon -= 360.0;
    } else if (minLon >= lon + 180.0) {
      lon += 360.0;
    }
    return maxLon - lon < 90.0 && lon - minLon < 90.0;
  }

  double pointSortKey(double lat, double lon) const {
    double pointLatRadians = lat * (std::numbers::pi / 180.0);
    double value = (1.0 - std::cos(centerLatRadians - pointLatRadians))
        + centerLatCos * std::cos(pointLatRadians)
            * (1.0 - std::cos((centerLon - lon)
                              * (std::numbers::pi / 180.0)));
    uint64_t bits = std::bit_cast<uint64_t>(value)
                  & UINT64_C(0xfffffffffffffff8);
    return std::bit_cast<double>(bits);
  }

public:
  BKDDistanceRelation(double centerLat, double centerLon,
                      double radiusMeters)
      : centerLat(centerLat), centerLon(centerLon),
        centerLatRadians(centerLat * (std::numbers::pi / 180.0)),
        centerLatCos(std::cos(centerLatRadians)), radiusMeters(radiusMeters),
        sortKey(0.0), axisLatitude(0.0), latMin(0), latMax(0), lonMin(0),
        lonMax(0) {
    geo::checkLatitude(centerLat);
    geo::checkLongitude(centerLon);
    if (!std::isfinite(radiusMeters) || radiusMeters < 0.0) {
      throw std::invalid_argument(
          "BKDDistanceRelation: radius must be finite and non-negative");
    }
    geo::BoundingBox box =
        geo::circleBoundingBox(centerLat, centerLon, radiusMeters);
    latMin = geo::encodeLatitude(box.minLat);
    latMax = geo::encodeLatitude(box.maxLat);
    lonMin = geo::encodeLongitude(box.minLon);
    lonMax = geo::encodeLongitude(box.maxLon);
    sortKey = geo::distanceQuerySortKey(radiusMeters);
    axisLatitude = geo::axisLat(centerLat, radiusMeters);
  }

  BKDRelation compare(int32_t cellLatMin, int32_t cellLatMax,
                      int32_t cellLonMin, int32_t cellLonMax) const {
    BKDLongitudeRelation lon = compareBKDLongitudeInterval(
        lonMin, lonMax, cellLonMin, cellLonMax);
    if (cellLatMax < latMin || latMax < cellLatMin || lon.outside) {
      return BKDRelation::OUTSIDE;
    }

    double minLat = geo::decodeLatitude(cellLatMin);
    double maxLat = geo::decodeLatitude(cellLatMax);
    double minLon = geo::decodeLongitude(cellLonMin);
    double maxLon = geo::decodeLongitude(cellLonMax);
    double minMin = pointSortKey(minLat, minLon);
    double minMax = pointSortKey(minLat, maxLon);
    double maxMin = pointSortKey(maxLat, minLon);
    double maxMax = pointSortKey(maxLat, maxLon);

    if ((centerLon < minLon || centerLon > maxLon)
        && (axisLatitude + geo::AXISLAT_ERROR < minLat
            || axisLatitude - geo::AXISLAT_ERROR > maxLat)
        && minMin > sortKey && minMax > sortKey
        && maxMin > sortKey && maxMax > sortKey) {
      return BKDRelation::OUTSIDE;
    }
    if (within90LonDegrees(centerLon, minLon, maxLon)
        && minMin <= sortKey && minMax <= sortKey
        && maxMin <= sortKey && maxMax <= sortKey) {
      return BKDRelation::INSIDE;
    }
    return BKDRelation::CROSSES;
  }

  LUXIR_INLINE bool matches(int32_t lat, int32_t lon) const {
    // One branch, since a point may miss the box by any side.
    if (!((lat >= latMin) & (lat <= latMax) & geo::longitudeInRange(lon, lonMin, lonMax))) return false;
    return pointSortKey(geo::decodeLatitude(lat), geo::decodeLongitude(lon))
        <= sortKey;
  }

  // Priced like a box test and not quoted: its verification is not measured.
  BKDPointCost pointCost() const { return {0.0, 0.0, false}; }
};

// A relation's answers precomputed on a grid of at most 64 x 64 cells over an
// encoded box, as in Lucene's GeoEncodingUtils, so most point tests are one
// lookup. Each cell holds the relation's own compare() of it, so a lookup
// answers like the relation's exact test for any point of the cell, and only
// CROSSES cells need that test.
struct BKDRelationGrid {
  static constexpr uint32_t ARITY = 64;

  std::span<const BKDRelation> cells;  // row-major, rows by latitude
  uint32_t latBase = 0;                // first row's biased latitude >> latShift
  uint32_t lonBase = 0;
  int32_t latShift = 0;
  int32_t lonShift = 0;
  uint32_t latCells = 0;
  uint32_t lonCells = 0;

  // The cell holding a point of the box the grid was built over.
  BKDRelation at(int32_t lat, int32_t lon) const {
    uint32_t row = (biased(lat) >> latShift) - latBase;
    uint32_t column = (biased(lon) >> lonShift) - lonBase;
    return cells[(size_t)row * lonCells + column];
  }

  // The share of cells that are CROSSES.
  double crossShare() const {
    if (cells.empty()) return 0.0;
    auto crosses = std::ranges::count(cells, BKDRelation::CROSSES);
    return (double)crosses / (double)cells.size();
  }

  // The encoded box {latMin, latMax, lonMin, lonMax} of the block of cells
  // from (row, column) spanning rows x columns.
  std::array<int32_t, 4> blockBox(uint32_t row, uint32_t column, uint32_t rows,
                                  uint32_t columns) const {
    uint64_t lat = (uint64_t)(latBase + row) << latShift;
    uint64_t lon = (uint64_t)(lonBase + column) << lonShift;
    return {unbiased(lat), unbiased(lat + ((uint64_t)rows << latShift) - 1),
            unbiased(lon), unbiased(lon + ((uint64_t)columns << lonShift) - 1)};
  }

  // Grid over the inclusive encoded box, which must not be empty or wrap.
  template <class Relation>
  static BKDRelationGrid build(MemPool& pool, const Relation& relation,
                               int32_t latMin, int32_t latMax,
                               int32_t lonMin, int32_t lonMax) {
    BKDRelationGrid grid;
    grid.latShift = shiftFor(biased(latMin), biased(latMax));
    grid.lonShift = shiftFor(biased(lonMin), biased(lonMax));
    grid.latBase = biased(latMin) >> grid.latShift;
    grid.lonBase = biased(lonMin) >> grid.lonShift;
    grid.latCells = (biased(latMax) >> grid.latShift) - grid.latBase + 1;
    grid.lonCells = (biased(lonMax) >> grid.lonShift) - grid.lonBase + 1;
    auto cells = pool.make_span<BKDRelation>((size_t)grid.latCells * grid.lonCells);
    grid.fill(relation, cells, 0, 0, ARITY);
    grid.cells = cells;
    return grid;
  }

private:
  // Compares the aligned size x size block at (row, column), clipped to the
  // grid, and fills it when that answer holds for each of its cells, else
  // splits it in four. A cell of a block that a bounding box rejects, or
  // that no edge touches, gets the same answer from its own compare(), so
  // the cells equal per-cell compares at a fraction of the calls.
  template <class Relation>
  void fill(const Relation& relation, std::span<BKDRelation> out, uint32_t row,
            uint32_t column, uint32_t size) const {
    if (row >= latCells || column >= lonCells) return;
    uint32_t rows = std::min(size, latCells - row);
    uint32_t columns = std::min(size, lonCells - column);
    auto [cellLatMin, cellLatMax, cellLonMin, cellLonMax] =
        blockBox(row, column, rows, columns);
    BKDRelation answer =
        relation.compare(cellLatMin, cellLatMax, cellLonMin, cellLonMax);
    if (answer != BKDRelation::CROSSES || size == 1) {
      for (uint32_t r = row; r < row + rows; r++) {
        std::fill_n(out.begin() + (ptrdiff_t)((size_t)r * lonCells + column), columns, answer);
      }
      return;
    }
    uint32_t half = size / 2;
    fill(relation, out, row, column, half);
    fill(relation, out, row, column + half, half);
    fill(relation, out, row + half, column, half);
    fill(relation, out, row + half, column + half, half);
  }

  // Encoded coordinates with the sign bit flipped, so unsigned order is
  // coordinate order.
  static uint32_t biased(int32_t value) { return (uint32_t)value ^ UINT32_C(0x80000000); }
  static int32_t unbiased(uint64_t value) { return (int32_t)((uint32_t)value ^ UINT32_C(0x80000000)); }

  // The smallest shift that maps [min, max] onto at most ARITY cells.
  static int32_t shiftFor(uint32_t min, uint32_t max) {
    int32_t shift = 0;
    while ((max >> shift) - (min >> shift) >= ARITY) shift++;
    return shift;
  }
};

// A union of polygons over decoded point coordinates (see geo::Polygon). A
// cell is INSIDE when one polygon holds all of it, OUTSIDE when every polygon
// misses it, and CROSSES otherwise. Against one polygon, a cell outside its
// bounding box is OUTSIDE; otherwise a cell that no ring edge touches lies
// wholly inside or wholly outside the polygon, and one corner decides which.
// The cell is widened by a tiny margin for the edge test so rounding cannot
// call a cell INSIDE while a point in it tests outside. A point test looks up
// the relation's grid first and runs the edge trees only in CROSSES cells.
// build() makes the trees and the grid once per query, in flat pool arrays,
// so copies of the relation share them.
struct BKDPolygonRelation {
  static constexpr double EDGE_MARGIN = 1e-9;

  // One polygon and its bounding box in encoded space.
  struct Part {
    geo::Polygon polygon;
    int32_t latMin;
    int32_t latMax;
    int32_t lonMin;
    int32_t lonMax;

    static Part of(const geo::Polygon& polygon) {
      return {polygon,
              geo::encodeLatitudeCeil(polygon.box.minLat),
              geo::encodeLatitude(polygon.box.maxLat),
              geo::encodeLongitudeCeil(polygon.box.minLon),
              geo::encodeLongitude(polygon.box.maxLon)};
    }

    BKDRelation compare(int32_t cellLatMin, int32_t cellLatMax,
                        int32_t cellLonMin, int32_t cellLonMax) const {
      if (cellLatMax < latMin || latMax < cellLatMin
          || cellLonMax < lonMin || lonMax < cellLonMin) {
        return BKDRelation::OUTSIDE;
      }
      double minLat = geo::decodeLatitude(cellLatMin);
      double maxLat = geo::decodeLatitude(cellLatMax);
      double minLon = geo::decodeLongitude(cellLonMin);
      double maxLon = geo::decodeLongitude(cellLonMax);
      if (polygon.edgeTouches(minLat - EDGE_MARGIN, maxLat + EDGE_MARGIN,
                              minLon - EDGE_MARGIN, maxLon + EDGE_MARGIN)) {
        return BKDRelation::CROSSES;
      }
      return polygon.contains(minLat, minLon)
          ? BKDRelation::INSIDE : BKDRelation::OUTSIDE;
    }

    bool matches(int32_t lat, int32_t lon) const {
      return latMin <= lat && lat <= latMax && lonMin <= lon && lon <= lonMax
          && polygon.contains(geo::decodeLatitude(lat),
                              geo::decodeLongitude(lon));
    }
  };

  std::span<const Part> parts;
  // The encoded bounding box of every part.
  int32_t latMin = std::numeric_limits<int32_t>::max();
  int32_t latMax = std::numeric_limits<int32_t>::min();
  int32_t lonMin = std::numeric_limits<int32_t>::max();
  int32_t lonMax = std::numeric_limits<int32_t>::min();
  BKDRelationGrid grid;
  BKDPointCost cost;

  // The trees and grid live in pool, which must outlive the relation and its
  // copies; the rings may go once this returns.
  static BKDPolygonRelation build(MemPool& pool,
                                  std::span<const geo::PolygonRings> polygons) {
    auto tree = [&pool](std::span<const geo::LatLon> ring) {
      return geo::EdgeTree::build(ring, pool.make_span<geo::Edge>(ring.size()));
    };
    auto parts = pool.make_span<Part>(polygons.size());
    for (size_t i = 0; i < polygons.size(); i++) {
      auto holes = pool.make_span<geo::EdgeTree>(polygons[i].holes.size());
      for (size_t h = 0; h < holes.size(); h++) holes[h] = tree(polygons[i].holes[h]);
      parts[i] = Part::of(geo::Polygon::of(tree(polygons[i].outer), holes));
    }
    BKDPolygonRelation relation(parts);
    if (relation.latMin <= relation.latMax && relation.lonMin <= relation.lonMax) {
      relation.grid = BKDRelationGrid::build(pool, relation, relation.latMin,
                                             relation.latMax, relation.lonMin,
                                             relation.lonMax);
    }
    relation.cost = relation.pointCostOf(relation.grid.crossShare());
    return relation;
  }

  BKDRelation compare(int32_t cellLatMin, int32_t cellLatMax,
                      int32_t cellLonMin, int32_t cellLonMax) const {
    if (cellLatMax < latMin || latMax < cellLatMin
        || cellLonMax < lonMin || lonMax < cellLonMin) {
      return BKDRelation::OUTSIDE;
    }
    bool crosses = false;
    for (const Part& part : parts) {
      BKDRelation relation =
          part.compare(cellLatMin, cellLatMax, cellLonMin, cellLonMax);
      if (relation == BKDRelation::INSIDE) return relation;
      crosses |= relation == BKDRelation::CROSSES;
    }
    return crosses ? BKDRelation::CROSSES : BKDRelation::OUTSIDE;
  }

  bool matches(int32_t lat, int32_t lon) const {
    if (lat < latMin || latMax < lat || lon < lonMin || lonMax < lon) {
      return false;
    }
    BKDRelation cell = grid.at(lat, lon);
    if (cell != BKDRelation::CROSSES) return cell == BKDRelation::INSIDE;
    return std::ranges::any_of(parts, [lat, lon](const Part& part) {
      return part.matches(lat, lon);
    });
  }

  BKDPointCost pointCost() const { return cost; }

private:
  explicit BKDPolygonRelation(std::span<const Part> parts) : parts(parts) {
    for (const Part& part : parts) {
      latMin = std::min(latMin, part.latMin);
      latMax = std::max(latMax, part.latMax);
      lonMin = std::min(lonMin, part.lonMin);
      lonMax = std::max(lonMax, part.lonMax);
    }
  }

  // One ring walk: a root-to-leaf descent, about log2 V nodes, for each edge
  // spanning the point's latitude, which averages the ring's summed edge
  // latitude extents over its own. Lucene's EdgeTree bound is O(k log V).
  static double walkNodes(const geo::EdgeTree& tree) {
    double low = tree.edges.front().low;
    double high = low;
    double spans = 0.0;
    for (const geo::Edge& edge : tree.edges) {
      high = std::max({high, edge.lat1, edge.lat2});
      spans += std::abs(edge.lat1 - edge.lat2);
    }
    double stabbed = high > low ? spans / (high - low) : 0.0;
    return (1.0 + stabbed) * std::log2((double)tree.edges.size() + 1.0);
  }

  static double boxArea(int32_t latLow, int32_t latHigh, int32_t lonLow, int32_t lonHigh) {
    if (latHigh < latLow || lonHigh < lonLow) return 0.0;
    return ((double)latHigh - latLow + 1.0) * ((double)lonHigh - lonLow + 1.0);
  }

  // The model counts in half box tests: two box tests for the box and grid
  // lookups, one per part's box check, and 3 per walked node. A point walks
  // the parts whose box holds it, so each part's walks are weighted by its
  // box's share of the union box; a point beside a boundary is in at least
  // one part's box, so the weights scale up to sum to at least one. That
  // point lands in a crossing grid cell and pays the walks in full; a point
  // anywhere in the box pays them in the grid's crossing share. Fitted on
  // noisy circles of 100 to 100k vertices to within 25% of GeoBM's measured
  // ratio to a box test (release, 2026-11-03).
  BKDPointCost pointCostOf(double crossShare) const {
    double area = boxArea(latMin, latMax, lonMin, lonMax);
    double checks = 0.0;
    double shares = 0.0;
    double walks = 0.0;
    for (const Part& part : parts) {
      double share = area > 0.0
          ? boxArea(part.latMin, part.latMax, part.lonMin, part.lonMax) / area : 0.0;
      double nodes = walkNodes(part.polygon.outer);
      for (const geo::EdgeTree& hole : part.polygon.holes) nodes += walkNodes(hole);
      checks += 2.0;
      shares += share;
      walks += share * 3.0 * nodes;
    }
    if (shares > 0.0 && shares < 1.0) walks /= shares;
    double crossing = checks + walks;
    auto extra = [](double halves) { return (halves / 2.0 - 1.0) * BOX_TEST_POINTS; };
    return {extra(4.0 + crossing), extra(4.0 + crossShare * crossing), true};
  }
};

// Which leaves a reader of a cached image holds. ON_DEMAND opens only the
// directory: a traversal then reads the leaves of leafRuns(), through the
// reader withLeaves() returns. Direct images are addressed whole either way.
enum class BKDLeaves : uint8_t { WHOLE, ON_DEMAND };

template <class PointTraits>
class BasicBKDReader {
public:
  using Scalar = typename PointTraits::Scalar;
  using Unsigned = typename PointTraits::Unsigned;
  using CoordinateCodec = typename PointTraits::CoordinateCodec;
  using Writer = BasicBKDWriter<PointTraits>;
  using InnerNode = typename Writer::InnerNode;
  using LeafHeader = typename Writer::LeafHeader;

  struct LeafInfo {
    uint16_t count;
    uint8_t docCodec;
    uint8_t docBits;
    uint8_t bits0;
    uint8_t bits1;
    uint32_t docBase;
    uint32_t docBytes;
    Scalar min0;
    Scalar min1;
    uint32_t bytes0;
    uint32_t bytes1;
    const char* payload;  // The docids, then dimension 0, then dimension 1.
  };

  struct Point {
    Scalar dim0;
    Scalar dim1;
    int32_t docid;

    bool operator==(const Point&) const = default;
  };

  struct CountResult {
    uint64_t exactCount;
  };

  struct EstimateResult {
    uint64_t estimatedCount;
    uint64_t upperBound;
    // Points of the crossing leaves, which an intersection tests one by one.
    uint64_t crossingPoints = 0;
  };

  struct Scratch {
    std::span<uint32_t> docs;
    std::span<Unsigned> dim0;
    std::span<Unsigned> dim1;
  };

  // Leaves [first, end) a relation keeps: accepted whole, or one it crosses.
  struct LeafCells {
    uint32_t first;
    uint32_t end;
    bool crosses;
  };

  // Leaves [first, end), read together. The caller keeps the bytes at data,
  // the start of the first leaf, held while a reader uses them.
  struct LeafRun {
    uint32_t first;
    uint32_t end;
    const char* data = nullptr;
  };

private:
  const char* points = nullptr;  // Start of the encoded leaves, null when they are read on demand.
  std::span<const LeafRun> runs;  // The held leaves of a reader without points, ascending.
  const char* innerNodeData = nullptr;
  const char* min0Data = nullptr;
  const char* max0Data = nullptr;
  const char* min1Data = nullptr;
  const char* max1Data = nullptr;
  const char* leafPointerData = nullptr;
  uint64_t metaOffset = 0;
  uint64_t pointsCount = 0;
  uint64_t byteSize = 0;
  uint32_t leavesCount = 0;
  uint16_t leafSizeMax = 0;

  template <class T>
  static T load(const char* ptr) {
    T value;
    memcpy(&value, ptr, sizeof(value));
    return value;
  }

  [[noreturn]] static void invalid(const char* reason) {
    throw std::runtime_error(std::string("BKDReader: ") + reason);
  }

  LUXIR_INLINE const char* leafBytes(uint32_t leafIndex) const {
    return points ? points + leafFP(leafIndex) : heldLeafBytes(leafIndex);
  }

  LUXIR_NOINLINE const char* heldLeafBytes(uint32_t leafIndex) const {
    auto run = std::ranges::upper_bound(runs, leafIndex, {}, &LeafRun::first);
    if (run == runs.begin() || leafIndex >= (--run)->end) throw std::logic_error("BKDReader: leaf is not held");
    return run->data + (leafFP(leafIndex) - leafFP(run->first));
  }

  void init(const char* leaves, uint64_t leavesBytes, std::span<const char> directory,
            uint64_t directoryOffset) {
    static_assert(std::endian::native == std::endian::little);
    if (!leavesBytes) invalid("points index is absent");
    if (directory.size() < Writer::FIXED_HEADER_SIZE) invalid("truncated metadata header");
    points = leaves;
    metaOffset = leavesBytes;
    const char* meta = directory.data();
    auto header = load<typename Writer::FixedHeader>(meta);
    if (header.magic != Writer::MAGIC) invalid("bad magic");
    if (header.version != Writer::VERSION) invalid("unsupported version");
    if (header.formatKind != Writer::FORMAT_KIND) {
      invalid("unsupported format kind");
    }
    if (header.reserved != 0x11) invalid("bad metadata reserved byte");
    if (header.flags != Writer::FLAGS) invalid("unsupported metadata flags");
    if (header.maxPointsPerLeaf == 0) {
      invalid("maxPointsPerLeaf must be positive");
    }
    if (header.bytesPerDim != Writer::BYTES_PER_DIM
        || header.numIndexDims != Writer::NUM_INDEX_DIMS
        || header.numDataDims != Writer::NUM_DATA_DIMS) {
      invalid("unsupported dimensions");
    }
    if (header.padding[0] != 0x11 || header.padding[1] != 0x11
        || header.padding[2] != 0x11) {
      invalid("bad metadata padding");
    }
    if (header.leafCount == 0) invalid("leafCount must be positive");
    if (header.pointCount == 0) invalid("pointCount must be positive");

    leavesCount = header.leafCount;
    leafSizeMax = header.maxPointsPerLeaf;
    pointsCount = header.pointCount;
    uint64_t expectedLeaves = PointsWriter::leafCount(pointsCount, leafSizeMax);
    if (expectedLeaves != leavesCount) {
      invalid("leafCount does not match pointCount");
    }

    auto directoryOff = Writer::directoryOffset(directoryOffset);
    uint64_t innerBytes = (uint64_t)(leavesCount - 1) * sizeof(InnerNode);
    if (Writer::directoryBytes(directoryOffset, leavesCount) != directory.size()) {
      invalid("truncated metadata arrays");
    }
    byteSize = leavesBytes + directory.size();
    innerNodeData = meta + directoryOff;
    min0Data = innerNodeData + innerBytes;
    max0Data = min0Data + (uint64_t)leavesCount * sizeof(Scalar);
    min1Data = max0Data + (uint64_t)leavesCount * sizeof(Scalar);
    max1Data = min1Data + (uint64_t)leavesCount * sizeof(Scalar);
    leafPointerData = max1Data + (uint64_t)leavesCount * sizeof(Scalar);

    if (leafFP(0) != 0) invalid("first leaf pointer must be zero");
    if (leafFP(leavesCount) != metaOffset) {
      invalid("final leaf pointer does not equal pointsMetaOff");
    }
  }

  static uint32_t numLeftLeaves(uint32_t leaves) {
    if (leaves <= 1) return 0;
    uint32_t floorPower = 1U << (31 - std::countl_zero(leaves));
    return floorPower / 2
         + std::min(leaves - floorPower, floorPower / 2);
  }

  void validateTree(uint32_t nodeId, uint32_t leaves,
                    Scalar cell0Min, Scalar cell0Max,
                    Scalar cell1Min, Scalar cell1Max) const {
    if (leaves == 1) return;
    InnerNode node = innerNode(nodeId);
    if (node.splitDim == 0) {
      if (node.splitValue < cell0Min || node.splitValue > cell0Max) {
        invalid("dimension 0 split is outside its cell");
      }
    } else {
      if (node.splitValue < cell1Min || node.splitValue > cell1Max) {
        invalid("dimension 1 split is outside its cell");
      }
    }
    uint32_t leftLeaves = numLeftLeaves(leaves);
    if (node.splitDim == 0) {
      validateTree(nodeId * 2, leftLeaves, cell0Min, node.splitValue,
                   cell1Min, cell1Max);
      validateTree(nodeId * 2 + 1, leaves - leftLeaves, node.splitValue,
                   cell0Max, cell1Min, cell1Max);
    } else {
      validateTree(nodeId * 2, leftLeaves, cell0Min, cell0Max,
                   cell1Min, node.splitValue);
      validateTree(nodeId * 2 + 1, leaves - leftLeaves, cell0Min,
                   cell0Max, node.splitValue, cell1Max);
    }
  }

  void decodeDocids(const LeafInfo& info, std::span<uint32_t> docs) const {
    const char* payload = info.payload;
    if (info.docCodec == Writer::DOC_CONTIG) {
      for (uint32_t i = 0; i < info.count; i++) docs[i] = info.docBase + i;
    } else if (info.docCodec == Writer::DOC_FOR) {
      uint32_t read = IndexCodec::numericCodec.decodeWithMeta(
          payload, docs.data(), info.count, info.docBits);
      if (read != info.docBytes) invalid("FOR decoder byte length mismatch");
      for (uint32_t i = 0; i < info.count; i++) {
        uint64_t doc = (uint64_t)info.docBase + docs[i];
        if (doc > (uint64_t)std::numeric_limits<int32_t>::max()) {
          invalid("decoded docid exceeds int32");
        }
        docs[i] = (uint32_t)doc;
      }
    } else if (info.docCodec == Writer::DOC_BITSET) {
      uint32_t size = 0;
      uint32_t wordBase = info.docBase >> 6;
      uint32_t wordCount = info.docBytes / sizeof(uint64_t);
      for (uint32_t wordIndex = 0; wordIndex < wordCount; wordIndex++) {
        uint64_t word = load<uint64_t>(
            payload + (uint64_t)wordIndex * sizeof(uint64_t));
        while (word != 0) {
          if (size == info.count) invalid("BITSET popcount exceeds count");
          uint32_t bit = (uint32_t)std::countr_zero(word);
          docs[size++] = (wordBase + wordIndex) * 64 + bit;
          word &= word - 1;
        }
      }
      if (size != info.count) invalid("BITSET popcount does not match count");
    } else {
      invalid("reserved docid codec");
    }
  }

  void decodeCoordinates(const LeafInfo& info,
                         std::span<Unsigned> dim0Residuals,
                         std::span<Unsigned> dim1Residuals) const {
    const char* dim0Payload = info.payload + info.docBytes;
    const char* dim1Payload = dim0Payload + info.bytes0;
    uint32_t dim0Read = CoordinateCodec::decode(
        dim0Payload, info.count, info.bits0, dim0Residuals);
    uint32_t dim1Read = CoordinateCodec::decode(
        dim1Payload, info.count, info.bits1, dim1Residuals);
    if (dim0Read != info.bytes0 || dim1Read != info.bytes1) {
      invalid("coordinate decoder byte length mismatch");
    }
  }

  template <class EmitDoc, class EmitRun, class EmitWord>
  void emitLeafDocids(const LeafInfo& info, std::span<uint32_t> docScratch, EmitDoc& emitDoc,
                      EmitRun& emitRun, EmitWord& emitWord) const {
    const char* payload = info.payload;
    if (info.docCodec == Writer::DOC_CONTIG) {
      emitRun((int32_t)info.docBase, (int32_t)(info.docBase + info.count));
      return;
    }
    if (info.docCodec == Writer::DOC_BITSET) {
      int32_t wordBase = (int32_t)(info.docBase >> 6);
      uint32_t wordCount = info.docBytes / sizeof(uint64_t);
      for (uint32_t i = 0; i < wordCount; i++) {
        uint64_t word = load<uint64_t>(payload + (uint64_t)i * sizeof(uint64_t));
        if (word != 0) emitWord(wordBase + (int32_t)i, word);
      }
      return;
    }
    decodeDocids(info, docScratch);
    for (uint16_t i = 0; i < info.count; i++) emitDoc((int32_t)docScratch[i]);
  }

  // Visits the cells a relation keeps, in leaf order: inside(firstLeaf, leaves)
  // for subtrees it accepts whole, and leaf(index, tight) for each other leaf
  // whose own bounds it does not miss, with their relation. Reads only the
  // directory.
  template <class Relation, class Inside, class Leaf>
  void visitCells(Relation& relation, Inside inside, Leaf leaf) const {
    auto visit = [&](auto&& self, uint32_t nodeId, uint32_t leaves,
                     uint32_t firstLeaf, Scalar cell0Min,
                     Scalar cell0Max, Scalar cell1Min,
                     Scalar cell1Max) -> void {
      BKDRelation relationToCell = relation.compare(
          cell0Min, cell0Max, cell1Min, cell1Max);
      if (relationToCell == BKDRelation::OUTSIDE) return;
      if (relationToCell == BKDRelation::INSIDE) {
        inside(firstLeaf, leaves);
        return;
      }
      if (leaves != 1) {
        InnerNode node = innerNode(nodeId);
        uint32_t leftLeaves = numLeftLeaves(leaves);
        if (node.splitDim == 0) {
          self(self, nodeId * 2, leftLeaves, firstLeaf, cell0Min,
               node.splitValue, cell1Min, cell1Max);
          self(self, nodeId * 2 + 1, leaves - leftLeaves,
               firstLeaf + leftLeaves, node.splitValue, cell0Max,
               cell1Min, cell1Max);
        } else {
          self(self, nodeId * 2, leftLeaves, firstLeaf, cell0Min,
               cell0Max, cell1Min, node.splitValue);
          self(self, nodeId * 2 + 1, leaves - leftLeaves,
               firstLeaf + leftLeaves, cell0Min, cell0Max,
               node.splitValue, cell1Max);
        }
        return;
      }

      BKDRelation tight = relation.compare(
          leafMin0(firstLeaf), leafMax0(firstLeaf),
          leafMin1(firstLeaf), leafMax1(firstLeaf));
      if (tight != BKDRelation::OUTSIDE) leaf(firstLeaf, tight);
    };
    visit(visit, 1, leavesCount, 0,
          std::numeric_limits<Scalar>::min(), std::numeric_limits<Scalar>::max(),
          std::numeric_limits<Scalar>::min(), std::numeric_limits<Scalar>::max());
  }

  void checkCountScratch(const Scratch& scratch) const {
    if (scratch.dim0.size() < leafSizeMax || scratch.dim1.size() < leafSizeMax) {
      throw std::invalid_argument("BKDReader: count scratch is too small");
    }
  }

  void checkIntersectScratch(const Scratch& scratch) const {
    if (scratch.docs.size() < leafSizeMax || scratch.dim0.size() < leafSizeMax
        || scratch.dim1.size() < leafSizeMax) {
      throw std::invalid_argument("BKDReader: intersect scratch is too small");
    }
  }

  template <class Relation, class EmitDoc, class EmitRun, class EmitWord>
  void emitCells(const LeafCells& cells, const Relation& relation, const Scratch& scratch,
                 EmitDoc& emitDoc, EmitRun& emitRun, EmitWord& emitWord) const {
    if (!cells.crosses) {
      for (uint32_t leaf = cells.first; leaf < cells.end; leaf++) {
        pollReadWindow();
        emitLeafDocids(leafInfo(leaf), scratch.docs, emitDoc, emitRun, emitWord);
      }
      return;
    }
    pollReadWindow();
    LeafInfo info = leafInfo(cells.first);
    decodeDocids(info, scratch.docs);
    decodeCoordinates(info, scratch.dim0, scratch.dim1);
    for (uint16_t i = 0; i < info.count; i++) {
      Scalar decoded0 = (Scalar)((Unsigned)info.min0 + scratch.dim0[i]);
      Scalar decoded1 = (Scalar)((Unsigned)info.min1 + scratch.dim1[i]);
      if (relation.matches(decoded0, decoded1)) {
        emitDoc((int32_t)scratch.docs[i]);
      }
    }
  }

  template <class Relation>
  uint64_t countLeaf(uint32_t leaf, const Relation& relation, const Scratch& scratch) const {
    pollReadWindow();
    LeafInfo info = leafInfo(leaf);
    decodeCoordinates(info, scratch.dim0, scratch.dim1);
    // Counted in a local, which the compiler can keep in vector registers.
    uint32_t matched = 0;
    for (uint32_t i = 0, points = info.count; i < points; i++) {
      Scalar decoded0 = (Scalar)((Unsigned)info.min0 + scratch.dim0[i]);
      Scalar decoded1 = (Scalar)((Unsigned)info.min1 + scratch.dim1[i]);
      matched += relation.matches(decoded0, decoded1);
    }
    return matched;
  }

public:
  BasicBKDReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo,
                 BKDLeaves read = BKDLeaves::WHOLE) {
    const auto* part = fieldInfo.points();
    if (!part) invalid("points index is absent");
    auto& core = reader.core();
    auto directory = fieldInfo.pointsDirectory();
    const char* leaves = nullptr;
    if (read == BKDLeaves::WHOLE || !core.isCached(part->leaves())) {
      leaves = core.slice(part->leaves(), PartKind::POINTS).data();
    }
    init(leaves, part->leavesBytes, core.slice(directory, PartKind::POINTS_INDEX), directory.location.offset());
    auto count = fieldInfo.pointCount();
    if (leafCount() != fieldInfo.pointLeafCount() || maxPointsPerLeaf() != part->maxPointsPerLeaf
        || pointCount() != count) invalid("directory counts disagree with field record");
  }

  BasicBKDReader(const InputStream& input, uint64_t leavesOffset, uint64_t leavesBytes, uint64_t directoryBytes) {
    auto size = (uint64_t)input.size();
    if (leavesOffset > size || leavesBytes > size - leavesOffset
        || directoryBytes > size - leavesOffset - leavesBytes) invalid("points slice is out of bounds");
    auto directoryOffset = leavesOffset + leavesBytes;
    init(input.ptr(leavesOffset), leavesBytes, {input.ptr(directoryOffset), directoryBytes}, directoryOffset);
  }

  uint64_t pointCount() const { return pointsCount; }
  uint32_t leafCount() const { return leavesCount; }
  uint16_t maxPointsPerLeaf() const { return leafSizeMax; }
  uint64_t sizeInBytes() const { return byteSize; }

  // Whether leaves have to be bound (withLeaves) before they are read.
  bool readsOnDemand() const { return points == nullptr; }

  // This reader over the held runs, which outlive it.
  BasicBKDReader withLeaves(std::span<const LeafRun> held) const {
    BasicBKDReader bound = *this;
    if (held.size() == 1 && held[0].first == 0 && held[0].end == leavesCount) bound.points = held[0].data;
    else bound.runs = held;
    return bound;
  }

  // The leaves intersect() reads for a relation that keeps these cells, or
  // countIntersect() with crossingOnly, in ascending order. Leaves at most
  // gapBytes apart share a run. All leaves are one run when these are most of
  // the bytes, counting each further run as an eighth of them, or as the
  // megabyte a source delivers in about the time of a request.
  std::vector<LeafRun> leafRuns(std::span<const LeafCells> cells, bool crossingOnly, uint64_t gapBytes) const {
    std::vector<LeafRun> result;
    uint64_t bytes = 0;
    for (const auto& [first, end, crosses] : cells) {
      if (crossingOnly && !crosses) continue;
      if (!result.empty() && leafFP(first) - leafFP(result.back().end) <= gapBytes) {
        bytes += leafFP(end) - leafFP(result.back().end);
        result.back().end = end;
      } else {
        bytes += leafFP(end) - leafFP(first);
        result.push_back({first, end});
      }
    }
    if (!result.empty()) bytes += (result.size() - 1) * std::min<uint64_t>(metaOffset / 8, 1 << 20);
    // The cache too reads through gaps up to a quarter of what is asked for.
    if (bytes >= metaOffset / 5 * 4) result.assign(1, {0, leavesCount});
    return result;
  }

  // Points in leaves [firstLeaf, firstLeaf + leaves). Every leaf but the
  // last is full (the writer's partition; validate() checks it), so the
  // population follows from leaf positions without reading leaf headers.
  uint64_t leafRangePoints(uint32_t firstLeaf, uint32_t leaves) const {
    if ((uint64_t)firstLeaf + leaves > leavesCount) {
      throw std::out_of_range("BKDReader: leaf range");
    }
    uint64_t begin = (uint64_t)firstLeaf * leafSizeMax;
    uint64_t end = std::min(pointsCount,
                            ((uint64_t)firstLeaf + leaves) * leafSizeMax);
    return end - begin;
  }

  InnerNode innerNode(uint32_t nodeId) const {
    if (nodeId == 0 || nodeId >= leavesCount) {
      throw std::out_of_range("BKDReader: inner node id");
    }
    InnerNode node = load<InnerNode>(
        innerNodeData + (uint64_t)(nodeId - 1) * sizeof(InnerNode));
    if (node.splitDim > 1) invalid("invalid split dimension");
    if (node.reserved8 != 0x11 || node.reserved16 != 0x1111) {
      invalid("bad inner node reserved bytes");
    }
    return node;
  }

  LUXIR_INLINE Scalar leafMin0(uint32_t leafIndex) const {
    if (leafIndex >= leavesCount) throw std::out_of_range("BKDReader: leaf index");
    return load<Scalar>(min0Data + (uint64_t)leafIndex * sizeof(Scalar));
  }

  LUXIR_INLINE Scalar leafMax0(uint32_t leafIndex) const {
    if (leafIndex >= leavesCount) throw std::out_of_range("BKDReader: leaf index");
    return load<Scalar>(max0Data + (uint64_t)leafIndex * sizeof(Scalar));
  }

  LUXIR_INLINE Scalar leafMin1(uint32_t leafIndex) const {
    if (leafIndex >= leavesCount) throw std::out_of_range("BKDReader: leaf index");
    return load<Scalar>(min1Data + (uint64_t)leafIndex * sizeof(Scalar));
  }

  LUXIR_INLINE Scalar leafMax1(uint32_t leafIndex) const {
    if (leafIndex >= leavesCount) throw std::out_of_range("BKDReader: leaf index");
    return load<Scalar>(max1Data + (uint64_t)leafIndex * sizeof(Scalar));
  }

  uint64_t leafFP(uint32_t leafIndex) const {
    if (leafIndex > leavesCount) {
      throw std::out_of_range("BKDReader: leaf pointer index");
    }
    return load<uint64_t>(
        leafPointerData + (uint64_t)leafIndex * sizeof(uint64_t));
  }

  LeafInfo leafInfo(uint32_t leafIndex) const {
    if (leafIndex >= leavesCount) throw std::out_of_range("BKDReader: leaf index");
    uint64_t start = leafFP(leafIndex);
    uint64_t end = leafFP(leafIndex + 1);
    if (start >= end || end > metaOffset
        || end - start < Writer::LEAF_HEADER_SIZE) {
      invalid("invalid leaf slice");
    }
    const char* leaf = leafBytes(leafIndex);
    LeafHeader header = load<LeafHeader>(leaf);
    uint64_t fixedPayload = (uint64_t)Writer::LEAF_HEADER_SIZE
                          + header.docBytes + header.bytes0;
    if (fixedPayload > end - start) invalid("leaf payload lengths exceed slice");
    uint64_t bytes1 = end - start - fixedPayload;
    if (bytes1 > std::numeric_limits<uint32_t>::max()) {
      invalid("dimension 1 payload exceeds uint32");
    }
    return {header.count, header.docCodec, header.docBits, header.bits0,
            header.bits1, header.docBase, header.docBytes, header.min0,
            header.min1, header.bytes0, (uint32_t)bytes1, leaf + Writer::LEAF_HEADER_SIZE};
  }

  void validate() const {
    validateTree(1, leavesCount,
                 std::numeric_limits<Scalar>::min(), std::numeric_limits<Scalar>::max(),
                 std::numeric_limits<Scalar>::min(), std::numeric_limits<Scalar>::max());
    uint64_t countedPoints = 0;
    std::vector<uint32_t> docs(leafSizeMax);
    std::vector<Unsigned> dim0(leafSizeMax);
    std::vector<Unsigned> dim1(leafSizeMax);
    for (uint32_t i = 0; i < leavesCount; i++) {
      uint64_t start = leafFP(i);
      uint64_t end = leafFP(i + 1);
      if (start >= end) invalid("leaf pointers must be strictly increasing");
      if (end > metaOffset) invalid("leaf overlaps metadata");
      if (leafMin0(i) > leafMax0(i) || leafMin1(i) > leafMax1(i)) {
        invalid("invalid tight leaf bounds");
      }
      LeafInfo info = leafInfo(i);
      if (info.count == 0 || info.count > leafSizeMax) {
        invalid("invalid leaf point count");
      }
      if (i + 1 < leavesCount && info.count != leafSizeMax) {
        invalid("non-final leaf is not full");
      }
      if (info.docBase > (uint32_t)std::numeric_limits<int32_t>::max()) {
        invalid("docBase exceeds int32");
      }
      LeafHeader raw = load<LeafHeader>(leafBytes(i));
      if (raw.reserved != 0x1111 || raw.reserved2 != 0x11111111) {
        invalid("bad leaf reserved bytes");
      }
      if (info.min0 != leafMin0(i) || info.min1 != leafMin1(i)) {
        invalid("leaf minima do not match directory");
      }
      if (info.bits0 > std::numeric_limits<Unsigned>::digits
          || info.bits1 > std::numeric_limits<Unsigned>::digits) {
        invalid("coordinate bit width exceeds scalar width");
      }
      if (info.docCodec == Writer::DOC_CONTIG) {
        if (info.docBits != 0 || info.docBytes != 0) {
          invalid("invalid CONTIG metadata");
        }
        if ((uint64_t)info.docBase + info.count - 1
            > (uint64_t)std::numeric_limits<int32_t>::max()) {
          invalid("CONTIG docids exceed int32");
        }
      } else if (info.docCodec == Writer::DOC_FOR) {
        if (info.docBits > 31) invalid("FOR docBits exceeds 31");
        if (info.docBytes != LuxirSIMDFor::byteSize(info.count, info.docBits)) {
          invalid("invalid FOR byte length");
        }
      } else if (info.docCodec == Writer::DOC_BITSET) {
        if (info.docBits != 0) invalid("BITSET docBits must be zero");
        if (info.docBytes == 0 || info.docBytes % sizeof(uint64_t) != 0) {
          invalid("invalid BITSET byte length");
        }
        const char* payload = info.payload;
        uint32_t wordCount = info.docBytes / sizeof(uint64_t);
        uint64_t firstWord = load<uint64_t>(payload);
        uint32_t baseBit = info.docBase & 63;
        uint64_t belowBaseMask = baseBit == 0 ? 0 : (1ULL << baseBit) - 1ULL;
        if ((firstWord & belowBaseMask) != 0
            || (firstWord & (1ULL << baseBit)) == 0) {
          invalid("BITSET has bits below docBase or omits docBase");
        }
        uint64_t popcount = 0;
        for (uint32_t wordIndex = 0; wordIndex < wordCount; wordIndex++) {
          popcount += (uint64_t)std::popcount(load<uint64_t>(
              payload + (uint64_t)wordIndex * sizeof(uint64_t)));
        }
        if (popcount != info.count) invalid("BITSET popcount does not match count");
        uint64_t lastWord = load<uint64_t>(
            payload + (uint64_t)(wordCount - 1) * sizeof(uint64_t));
        if (lastWord == 0) invalid("BITSET has trailing zero words");
        uint32_t maxBit = 63 - (uint32_t)std::countl_zero(lastWord);
        uint64_t maxDocid = ((uint64_t)(info.docBase >> 6) + wordCount - 1) * 64
                          + maxBit;
        if (maxDocid > (uint64_t)std::numeric_limits<int32_t>::max()) {
          invalid("BITSET docid exceeds int32");
        }
        uint64_t expectedBytes =
            (((maxDocid >> 6) - ((uint64_t)info.docBase >> 6)) + 1)
            * sizeof(uint64_t);
        if (expectedBytes != info.docBytes) {
          invalid("BITSET byte length does not match docid span");
        }
      } else {
        invalid("reserved docid codec");
      }

      uint64_t expected0Bytes = CoordinateCodec::byteSize(info.count, info.bits0);
      uint64_t expected1Bytes = CoordinateCodec::byteSize(info.count, info.bits1);
      if (info.bytes0 != expected0Bytes || info.bytes1 != expected1Bytes) {
        invalid("invalid coordinate payload length");
      }
      decodeDocids(info, docs);
      for (uint16_t j = 1; j < info.count; j++) {
        if (docs[j] < docs[j - 1]) invalid("leaf docids are not ascending");
      }
      if (docs[0] != info.docBase) invalid("docBase is not the minimum docid");
      decodeCoordinates(info, dim0, dim1);
      Scalar actualMin0 = std::numeric_limits<Scalar>::max();
      Scalar actualMax0 = std::numeric_limits<Scalar>::min();
      Scalar actualMin1 = std::numeric_limits<Scalar>::max();
      Scalar actualMax1 = std::numeric_limits<Scalar>::min();
      for (uint16_t j = 0; j < info.count; j++) {
        Scalar decoded0 = (Scalar)((Unsigned)info.min0 + dim0[j]);
        Scalar decoded1 = (Scalar)((Unsigned)info.min1 + dim1[j]);
        actualMin0 = std::min(actualMin0, decoded0);
        actualMax0 = std::max(actualMax0, decoded0);
        actualMin1 = std::min(actualMin1, decoded1);
        actualMax1 = std::max(actualMax1, decoded1);
      }
      if (actualMin0 != leafMin0(i) || actualMax0 != leafMax0(i)
          || actualMin1 != leafMin1(i) || actualMax1 != leafMax1(i)) {
        invalid("decoded coordinates do not match tight bounds");
      }
      if (std::numeric_limits<uint64_t>::max() - countedPoints < info.count) {
        invalid("pointCount overflow");
      }
      countedPoints += info.count;
    }
    if (countedPoints != pointsCount) {
      invalid("leaf counts do not sum to pointCount");
    }
  }

  std::vector<Point> decodeLeaf(uint32_t leafIndex) const {
    LeafInfo info = leafInfo(leafIndex);
    std::vector<uint32_t> docs(info.count);
    std::vector<Unsigned> dim0(info.count);
    std::vector<Unsigned> dim1(info.count);
    decodeDocids(info, docs);
    decodeCoordinates(info, dim0, dim1);
    std::vector<Point> result(info.count);
    for (uint16_t i = 0; i < info.count; i++) {
      result[i] = {(Scalar)((Unsigned)info.min0 + dim0[i]),
                   (Scalar)((Unsigned)info.min1 + dim1[i]),
                   (int32_t)docs[i]};
    }
    return result;
  }

  std::vector<Point> readAll() const {
    std::vector<Point> result;
    result.reserve((size_t)pointsCount);
    for (uint32_t i = 0; i < leavesCount; i++) {
      std::vector<Point> leaf = decodeLeaf(i);
      result.insert(result.end(), leaf.begin(), leaf.end());
    }
    return result;
  }

  template <class Relation, class EmitDoc, class EmitRun, class EmitWord>
  void intersect(Relation&& relation, Scratch scratch, EmitDoc emitDoc,
                 EmitRun emitRun, EmitWord emitWord) const {
    checkIntersectScratch(scratch);
    visitCells(relation, [&](uint32_t firstLeaf, uint32_t leaves) {
      emitCells({firstLeaf, firstLeaf + leaves, false}, relation, scratch, emitDoc, emitRun, emitWord);
    }, [&](uint32_t leaf, BKDRelation tight) {
      emitCells({leaf, leaf + 1, tight == BKDRelation::CROSSES}, relation, scratch, emitDoc, emitRun, emitWord);
    });
  }

  // The same for a relation that keeps these cells, as estimateIntersect()
  // reported them.
  template <class Relation, class EmitDoc, class EmitRun, class EmitWord>
  void intersect(std::span<const LeafCells> kept, const Relation& relation, Scratch scratch,
                 EmitDoc emitDoc, EmitRun emitRun, EmitWord emitWord) const {
    checkIntersectScratch(scratch);
    for (const auto& cells : kept) emitCells(cells, relation, scratch, emitDoc, emitRun, emitWord);
  }

  template <class Relation>
  EstimateResult estimateIntersect(Relation&& relation) const {
    return estimateIntersect(relation, [](const LeafCells&) {});
  }

  // Reads only the directory. Calls keep(cells) for the cells the relation
  // keeps, in ascending order.
  template <class Relation, class Keep>
  EstimateResult estimateIntersect(Relation&& relation, Keep keep) const {
    uint64_t estimated = 0;
    uint64_t upper = 0;
    uint64_t crossing = 0;
    visitCells(relation, [&](uint32_t firstLeaf, uint32_t leaves) {
      uint64_t points = leafRangePoints(firstLeaf, leaves);
      estimated += points;
      upper += points;
      keep(LeafCells{firstLeaf, firstLeaf + leaves, false});
    }, [&](uint32_t leaf, BKDRelation tight) {
      uint64_t points = leafRangePoints(leaf, 1);
      upper += points;
      keep(LeafCells{leaf, leaf + 1, tight == BKDRelation::CROSSES});
      if (tight == BKDRelation::INSIDE) {
        estimated += points;
      } else {
        estimated += (points + 1) / 2;
        crossing += points;
      }
    });
    return {estimated, upper, crossing};
  }

  template <class Relation>
  CountResult countIntersect(Relation&& relation, Scratch scratch) const {
    checkCountScratch(scratch);
    uint64_t count = 0;
    visitCells(relation, [&](uint32_t firstLeaf, uint32_t leaves) {
      count += leafRangePoints(firstLeaf, leaves);
    }, [&](uint32_t leaf, BKDRelation tight) {
      count += tight == BKDRelation::INSIDE ? leafRangePoints(leaf, 1) : countLeaf(leaf, relation, scratch);
    });
    return {count};
  }

  // The same for a relation that keeps these cells, as estimateIntersect()
  // reported them.
  template <class Relation>
  CountResult countIntersect(std::span<const LeafCells> kept, const Relation& relation, Scratch scratch) const {
    checkCountScratch(scratch);
    uint64_t count = 0;
    for (const auto& [first, end, crosses] : kept) {
      count += crosses ? countLeaf(first, relation, scratch) : leafRangePoints(first, end - first);
    }
    return {count};
  }
};

using BKDReader = BasicBKDReader<BKDInt32Traits>;

} // namespace luxir
