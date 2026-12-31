// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <span>

#include "luxir/api/luxir_types.hpp"

namespace luxir {

// Score-only options. The fields follow the order of TypedWords::fields.
// An empty span means no field overrides.
struct TypedProximity {
  float weight = 1.0f;
  std::optional<float> start = {};
  std::optional<float> whole = {};
  std::span<const api::FieldProximity> fields = {};
  bool missing = true;

  bool operator==(const TypedProximity& that) const {
    return weight == that.weight && start == that.start && whole == that.whole
        && missing == that.missing && std::ranges::equal(fields, that.fields);
  }
};

} // namespace luxir
