// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <memory_resource>
#include <span>
#include <string_view>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/store/RequestControl.h"

namespace luxir::highlight {

class WorkCheck {
  RequestControl& control;
  unsigned steps = 0;
public:
  explicit WorkCheck(RequestControl& control) : control(control) {}
  void tick() {
    if ((++steps & 1023) == 0) control.check();
  }
};

struct Options {
  int maxFragments = 3;
  int size = 150;
  std::string_view preTag = "<em>";
  std::string_view postTag = "</em>";
  bool escape = true;
  bool parts = false;
};

struct Bytes {
  uint32_t start, end;  // Half-open source byte range.
  bool operator==(const Bytes&) const = default;
};

struct Match {
  uint32_t value, unit;
  uint32_t first, last;  // Inclusive position or byte-start coordinates.
  Bytes core;             // Bounds of the marks in this value.
};

struct Mark {
  uint32_t value;
  Bytes bytes;
  bool operator==(const Mark&) const = default;
};

struct Fragment {
  uint32_t value;
  Bytes bytes, core;
};

// Marks may overlap and may belong to matches outside the selected windows.
// Frequencies count a cross-value phrase once, even though it supplies several matches.
std::pmr::vector<Fragment> select(std::span<const std::string_view> values, std::span<Match> matches,
                                  std::span<const size_t> frequencies, uint32_t window,
                                  const Options& options, RequestControl& control,
                                  std::pmr::memory_resource& scratch,
                                  std::optional<std::function_ref<void(Match&)>> resolve = {});

// Each fragment contains at least one whole mark.
api::Val render(std::span<const std::string_view> values, std::span<const Fragment> fragments,
                std::span<Mark> marks, const Options& options, RequestControl& control,
                std::pmr::memory_resource& scratch, std::pmr::memory_resource& out);

} // namespace luxir::highlight
