// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "luxir/reader/ColumnShape.h"
#include "luxir/util/MemPool.h"
#include "luxir/value/ValueExpr.h"

namespace luxir {

class DocSet;

// How many values each document of a segment holds in a bare column, as
// count() reports it, read from the column shape (docs with the field plus
// end value ranks) without decoding a value. A nested descendant column
// counts the values of every row the owner holds. Without a shape or a
// mapping the segment has no such column and every document counts 0.
//
// Every stored value counts, repeats within a document included: an ARRAY
// keeps a repeated value and a SET holds it once, for every type. Only a
// FLOAT or DOUBLE column whose segment bounds do not rule out NaN decodes
// values: NaN is not a value, as in count(), and canonical NaN encodes above
// +Inf, so documents count from the column (`exact`).
struct BoundValueCounts {
  const ColumnShape* shape = nullptr;
  std::optional<ColumnShape::Cursor> cursor;
  BoundColumnRange* mapping = nullptr;
  // The column node, evaluated per document when it may hold NaN.
  BoundValueProgram* exact = nullptr;
  uint32_t node = 0;

  int64_t count(int32_t docid) {
    if (mapping == nullptr && exact == nullptr) [[likely]] {
      return cursor && cursor->seek(docid) ? cursor->count() : 0;
    }
    return countSlow(docid);
  }

  // Values of every document of the domain; a null domain is every document
  // of a segment without deletes. A whole segment reads metadata; a filtered
  // or deleted domain intersects the docs bitmap, or walks end value ranks
  // (or, for a small domain or a small complement, seeks its documents).
  int64_t countDomain(DocSet* domain, int32_t maxDoc);

private:
  // A nested owner's rows, or a document whose NaN does not count.
  int64_t countSlow(int32_t docid);
  int64_t countExact(int32_t docid);
  int64_t countShape(DocSet* domain, int32_t maxDoc);
  int64_t countDocs(DocSet* domain, int32_t maxDoc);
  int64_t countNonNaN(DocSet* domain, int32_t maxDoc);
};

// Binds the value counts of the bare column `input` roots for one segment.
// `values` is the input's bound program.
BoundValueCounts* bindValueCounts(MemPool& pool, const ValueProgram& input, BoundValueProgram& values,
                                  IndexReader::Segment& segment, ValueFieldInfos fields);

} // namespace luxir
