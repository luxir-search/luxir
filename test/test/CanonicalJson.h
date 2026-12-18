// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <glaze/glaze.hpp>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace luxir::test {

// The value with sorted object keys: a response does not promise their order.
inline std::string canonicalJson(const glz::generic_i64& value) {
  if (value.is_object()) {
    std::map<std::string, std::string> fields;
    for (const auto& [key, child] : value.get_object()) fields[key] = canonicalJson(child);
    return glz::write_json(fields).value();
  }
  if (value.is_array()) {
    std::vector<std::string> rows;
    for (const auto& child : value.get_array()) rows.push_back(canonicalJson(child));
    return glz::write_json(rows).value();
  }
  return glz::write_json(value).value();
}

inline std::string canonicalJsonText(std::string_view json) {
  glz::generic_i64 value;
  EXPECT_FALSE(glz::read_json(value, json));
  return canonicalJson(value);
}

} // namespace luxir::test
