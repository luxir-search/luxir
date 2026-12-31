// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>

namespace luxir {

inline std::string valueEndsName(std::string_view physical) {
  auto split = physical.rfind("__");
  std::string name(physical.substr(0, split));
  name.append("__endpos");
  if (split != std::string_view::npos) name.append("_").append(physical.substr(split + 2));
  return name;
}

} // namespace luxir
