// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string_view>

#include <boost/container/small_vector.hpp>

#include "luxir/reader/PointsReader.h"
#include "luxir/schema/FieldType.h"

namespace luxir {

// A nonempty decimal prefix. A valid prefix can still denote no stored values.
class NumericPrefix {
  std::string_view text;
  std::string_view whole;
  std::string_view fraction;
  bool dotted;
  bool negative;

  NumericPrefix(std::string_view text, std::string_view whole, std::string_view fraction, bool dotted, bool negative)
      : text(text), whole(whole), fraction(fraction), dotted(dotted), negative(negative) {}

public:
  using Intervals = boost::container::small_vector<PointsReader::ValueRange, 8>;

  static bool supports(const FieldType& type) {
    return FieldType::isNumericColumn(type.type()) && type.supports(FieldType::PREFIX);
  }

  static std::optional<NumericPrefix> parse(std::string_view text);
  bool accepts(const FieldType& type) const { return !dotted || type.type() != FieldType::INT; }
  bool canonical() const { return whole.size() <= 1 || whole.front() != '0'; }
  Intervals intervals(const FieldType& type) const;
};

} // namespace luxir
