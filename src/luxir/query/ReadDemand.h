// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include "SegmentSet.h"

namespace luxir {

enum ReadProduct : uint8_t {
  TERM_STATS = 1, TERM_DOCS = 2, TERM_POSITIONS = 4, FIELD_NORMS = 8,
};

struct ReadDemand {
  uint8_t products = 0;
  SegmentSet docs = SegmentSet::empty();
  SegmentSet positions = SegmentSet::empty();
  SegmentSet norms = SegmentSet::empty(); // Term-associated here; field entries hold unconditional norms.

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
    products |= wanted;
  }

  bool covers(uint8_t wanted, SegmentSet segments) const {
    return !(wanted & ~products)
        && (!(wanted & TERM_DOCS) || docs.covers(segments))
        && (!(wanted & TERM_POSITIONS) || positions.covers(segments))
        && (!(wanted & FIELD_NORMS) || norms.covers(segments));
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
