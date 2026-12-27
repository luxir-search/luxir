// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <span>
#include <vector>

#include "luxir/search/SegmentTableCache.h"

namespace luxir {

// A byte for each document of a segment that tells where its value of a
// numeric column stands among those of all documents. Few codes with known
// values stand for all documents, so whoever needs the most that a function of
// the column can give works that out once for each code, and then has it for
// any document without reading the column.
//
// Codes ascend with the largest value of a document. The nearer to either end
// of the column, the fewer documents have the same one.
class ColumnCodes {
  friend struct ColumnCodesPolicy;

public:
  static constexpr size_t MOST = 256;

  // The least and the largest value of the documents with a code, as stored
  // (see DecodedFieldRecord::scalarBounds).
  struct Values {
    int64_t min = INT64_MAX;
    int64_t max = INT64_MIN;
  };

private:
  std::vector<uint8_t> codes;
  std::vector<Values> values;

public:
  const uint8_t* byDoc() const { return codes.data(); }
  // By code. That of the documents without a value comes behind them. A code
  // that no document has is without values, too: then min is above max.
  std::span<const Values> known() const { return values; }
};

struct ColumnCodesPolicy {
  struct Settings {
    // All documents of a smaller segment are priced before a table is there.
    int32_t minDocs = 4096;

    bool eligible(const DecodedFieldRecord& field) const {
      return FieldType::isNumericColumn(field.type) && field.numberColumn() && field.docsWithField >= minDocs;
    }
  };

  using Data = ColumnCodes;
  struct BuildInfo {};
  static constexpr MetricStage stage = MetricStage::COLUMN_CODES_BUILD;
  static constexpr std::string_view limitOption = "search.column-codes-max-bytes";

  // In documents scored. To read a column twice costs as much as to score
  // about one in eight.
  static double work(const DecodedFieldRecord& field) { return field.docsWithField; }
  static double buildCost(const DecodedFieldRecord& field) { return (double)field.docsWithField / 8; }
  static double avoided(double scored, double) { return scored; }
  static double admissionWork(double misses, double) { return misses; }
  static bool paysFor(double lost, double saving) { return lost < saving || lost == 0; }
  static SegmentTableSize estimatedBytes(const DecodedFieldRecord& field, int32_t maxDoc);
  static auto build(SegmentTableCache<ColumnCodesPolicy>::BuildContext&, PostingsReader&,
                    const DecodedFieldRecord&, int64_t width)
      -> SegmentTableCache<ColumnCodesPolicy>::BuildContext::Result;
};

extern template class SegmentTableCache<ColumnCodesPolicy>;
extern template class SegmentTableFields<ColumnCodesPolicy>;
extern template class SegmentTableSearch<ColumnCodesPolicy>;

class ColumnCodesCache : public SegmentTableCache<ColumnCodesPolicy> {
public:
  using SegmentTableCache::SegmentTableCache;
};

class ColumnCodesFields : public SegmentTableFields<ColumnCodesPolicy> {
public:
  using SegmentTableFields::SegmentTableFields;
};

class ColumnCodesSearch {
  SegmentTableSearch<ColumnCodesPolicy> search;

public:
  // Pass how many documents a request may score that a table could pass over.
  // The codes stay for the life of this search.
  const ColumnCodes* find(const IndexReader&, const Segment&, const DecodedFieldRecord&, double scored);
};

} // namespace luxir
