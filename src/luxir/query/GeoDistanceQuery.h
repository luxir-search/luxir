// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <stdexcept>
#include <string_view>

#include "luxir/query/BKDQueryWeight.h"
#include "luxir/query/GeoPointSource.h"
#include "luxir/query/Query.h"
#include "luxir/reader/BKDReader.h"
#include "luxir/util/geo.h"
#include "CatalogPredicates.h"

namespace luxir {

class GeoDistanceQuery final : public Query {
  std::string_view field;
  double centerLatitude;
  double centerLongitude;
  double radiusMeters;

public:
  bool recoverableAsPredicate() const noexcept override { return true; }

  static constexpr std::string_view QUERY_NAME = "GeoDistanceQuery";
  using PointSource = GeoPointSource;
  using Weight = BKDQueryWeight<GeoDistanceQuery, BKDDistanceRelation>;

  GeoDistanceQuery(std::string_view field, double centerLatitude,
                   double centerLongitude, double radiusMeters)
      : Query(QueryKind::GEO_DISTANCE), field(field),
        centerLatitude(centerLatitude),
        centerLongitude(centerLongitude), radiusMeters(radiusMeters) {
    geo::checkLatitude(centerLatitude);
    geo::checkLongitude(centerLongitude);
    if (!std::isfinite(radiusMeters) || radiusMeters < 0.0) {
      throw std::invalid_argument("radius must be finite and non-negative");
    }
  }

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const GeoDistanceQuery&>(other);
    return field == rhs.field
        && std::bit_cast<uint64_t>(centerLatitude)
            == std::bit_cast<uint64_t>(rhs.centerLatitude)
        && std::bit_cast<uint64_t>(centerLongitude)
            == std::bit_cast<uint64_t>(rhs.centerLongitude)
        && std::bit_cast<uint64_t>(radiusMeters)
            == std::bit_cast<uint64_t>(rhs.radiusMeters);
  }

  uint64_t hashImpl() const override {
    uint64_t value = mixHash(Query::hashImpl(), field);
    value = mixHash(value, std::bit_cast<uint64_t>(centerLatitude));
    value = mixHash(value, std::bit_cast<uint64_t>(centerLongitude));
    return mixHash(value, std::bit_cast<uint64_t>(radiusMeters));
  }

  std::string_view getField() const { return field; }
  double getCenterLatitude() const { return centerLatitude; }
  double getCenterLongitude() const { return centerLongitude; }
  double getRadiusMeters() const { return radiusMeters; }
  bool isEmpty() const { return false; }

  // The circle's bounding box against the field's bounding box.
  MatchState mayMatch(const CatalogSummaryView& view) const override {
    BKDDistanceRelation relation(centerLatitude, centerLongitude, radiusMeters);
    return proof::geoMatch(view, field, relation.latMin, relation.latMax, relation.lonMin, relation.lonMax);
  }
  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendString(field);
    out.appendDouble(centerLatitude);
    out.appendDouble(centerLongitude);
    out.appendDouble(radiusMeters);
    return FilterKeyScope::SEGMENT_STABLE;
  }

  BKDDistanceRelation makeRelation() const {
    return {centerLatitude, centerLongitude, radiusMeters};
  }

  void declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                    float multiplier) const override;
  Query::Weight* createWeight(Context& context, int32_t flags,
                              float multiplier = 1.0f) override;
};

} // namespace luxir
