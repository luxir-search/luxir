// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "FuzzTarget.h"

namespace luxir::fuzz {

std::vector<Target>& registry() {
  static std::vector<Target> targets;
  return targets;
}

const Target* find(std::string_view name) {
  for (const auto& target : registry()) {
    if (name == target.name) return &target;
  }
  return nullptr;
}

}  // namespace luxir::fuzz
