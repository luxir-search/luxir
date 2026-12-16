// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

#include "luxir/schema/ValCoerce.h"
#include "luxir/util/StrRef.h"

namespace luxir::sparse {

inline std::string_view term(uint32_t index, std::span<char> buf) {
  return coerce::toTextScalar((int64_t)index, {}, buf);
}

template<class Error>
std::string_view checkTerm(std::string_view key, std::string_view field) {
  if (key.empty()) {
    throw Error(fmt::format("Field '{}': empty sparse vector dimension", field), "invalid_value");
  }
  PackedTerm::TermBuffer scratch;
  auto fitted = PackedTerm::fitTerm(TermPolicy::REJECT, key, scratch);
  if (!fitted) {
    throw Error(fmt::format("Field '{}': sparse vector dimension is {} bytes; maximum is {}",
                            field, key.size(), PackedTerm::MAX_LEN), "invalid_value");
  }
  return *fitted; // REJECT either returns the input view or fails.
}

template<class Error, class Weight>
Weight checkWeight(Weight weight, std::string_view field) {
  if (!std::isfinite(weight) || weight < 0) {
    throw Error(fmt::format("Field '{}': sparse vector weight must be finite and nonnegative", field));
  }
  return weight;
}

} // namespace luxir::sparse
