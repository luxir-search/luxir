// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <span>
#include <stdint.h>
#include <string_view>

namespace luxir {

class SimilarPattern;

bool hasDecimalDigit(std::string_view text);

// The least distance under the usual adjacent-swap rules, disallowing any
// edit of a decimal digit. For a beginning, consider every whole-code-point
// prefix, just as SimilarPattern does.
std::optional<int> digitPreservingEdits(const SimilarPattern&, std::string_view term);

// Both strings start after the matched literal lead.
std::optional<int> digitPreservingEdits(std::span<const uint32_t> typed, std::string_view term,
                                        int edits, std::span<const uint8_t> positions);

} // namespace luxir
