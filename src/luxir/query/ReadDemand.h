// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include "SegmentSet.h"

namespace luxir {

// TERM_DICTIONARY is field-wide: the routing data and every term block, for
// queries that scan the dictionary instead of seeking named terms. The
// FIELD_PARTS products are field-wide too, read whole by numeric ranges: the
// documents with a value, the number column (with those documents) and the
// points. Two-dimensional points (geo and range fields) mean their directory
// alone: the query picks leaves from it.
enum ReadProduct : uint8_t {
  TERM_STATS = 1, TERM_DOCS = 2, TERM_POSITIONS = 4, FIELD_NORMS = 8, TERM_DICTIONARY = 16,
  FIELD_PRESENCE = 32, FIELD_COLUMN = 64, FIELD_POINTS = 128,
};
inline constexpr uint8_t FIELD_PARTS = FIELD_PRESENCE | FIELD_COLUMN | FIELD_POINTS;

struct ReadDemand {
  uint8_t products = 0;
  SegmentSet docs = SegmentSet::empty();
  SegmentSet positions = SegmentSet::empty();
  SegmentSet norms = SegmentSet::empty(); // Term-associated here; field entries hold unconditional norms.
  SegmentSet dictionary = SegmentSet::empty(); // Field entries only.
  SegmentSet presence = SegmentSet::empty(); // Field entries only, as are column and points.
  SegmentSet column = SegmentSet::empty();
  SegmentSet points = SegmentSet::empty();

  void add(auto&& pool, uint8_t wanted, SegmentSet segments) {
    auto oldDocs = docs;
    auto oldPositions = positions;
    if (wanted & TERM_DOCS) docs = docs.unite(pool, segments);
    if (wanted & TERM_POSITIONS) positions = (wanted & TERM_DOCS) && oldPositions == oldDocs
        ? docs : positions.unite(pool, segments);
    if (wanted & FIELD_NORMS) {
      if ((wanted & TERM_DOCS) && norms == oldDocs) norms = docs;
      else if ((wanted & TERM_POSITIONS) && norms == oldPositions) norms = positions;
      else norms = norms.unite(pool, segments);
    }
    if (wanted & TERM_DICTIONARY) dictionary = dictionary.unite(pool, segments);
    if (wanted & FIELD_PRESENCE) presence = presence.unite(pool, segments);
    if (wanted & FIELD_COLUMN) column = column.unite(pool, segments);
    if (wanted & FIELD_POINTS) points = points.unite(pool, segments);
    products |= wanted;
  }

  bool covers(uint8_t wanted, SegmentSet segments) const {
    return !(wanted & ~products)
        && (!(wanted & TERM_DOCS) || docs.covers(segments))
        && (!(wanted & TERM_POSITIONS) || positions.covers(segments))
        && (!(wanted & FIELD_NORMS) || norms.covers(segments))
        && (!(wanted & TERM_DICTIONARY) || dictionary.covers(segments))
        && (!(wanted & FIELD_PRESENCE) || presence.covers(segments))
        && (!(wanted & FIELD_COLUMN) || column.covers(segments))
        && (!(wanted & FIELD_POINTS) || points.covers(segments));
  }

  // The FIELD_PARTS products wanted in one segment.
  uint8_t fieldParts(size_t segment) const {
    if (!(products & FIELD_PARTS)) return 0;
    return (presence.test(segment) ? FIELD_PRESENCE : 0) | (column.test(segment) ? FIELD_COLUMN : 0)
        | (points.test(segment) ? FIELD_POINTS : 0);
  }
};

struct SegmentUse;

// The declared dependency chain is recorded independently of the weight's use.
struct VerifiedRead {
  const SegmentUse* proof = nullptr;
  size_t segments = 0;
  std::string path;
  bool widenPositions = false; // Negative test injects a product with the root's scope.

  void checkProducts(uint8_t products, SegmentSet actual) const;
};

} // namespace luxir
