// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

#include "Query.h"
#include "luxir/schema/FieldType.h"

namespace luxir {

// How a wildcard or regex query checks the values that are too long to be
// indexed whole, against the field's stored values or, for a field that is not
// stored, the values its documents' sources hold. All views are borrowed.
struct LongValuePattern {
  std::string_view storedField;
  // The stored resource; empty reads the values from the source.
  std::string_view resource;
  // The type of the queried field: its normalizer and long-term policy.
  const FieldType* type = nullptr;
  // The literal every match starts with, cut to what every fitted term keeps.
  std::string_view keptPrefix;
  // The prefix that stands in for the pattern where values cannot be read.
  std::optional<std::string_view> fittedPrefix;

  // Whether the segment may hold long values and they can be read back.
  bool verifies(IndexReader::Segment& segment, const DecodedFieldRecord& field) const;
  // The segment may hold long values, but has no stored values to check.
  bool cannotVerify(IndexReader::Segment& segment, const DecodedFieldRecord& field) const;
};

} // namespace luxir
