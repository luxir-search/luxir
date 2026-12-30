// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string_view>

#include "luxir/api/luxir_types.hpp"

namespace luxir {

// Identifies searches that can be expected to cost about the same: those of one
// collection with the same operations, queries, fields and options.  What a
// search looks for does not count, only its size: the number of words of a text
// or of values in a list, and the magnitude of a number.  Never zero.
uint64_t searchShape(std::string_view tenant, const api::SearchRequest& request);

}
