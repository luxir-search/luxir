// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory_resource>

#include "luxir/api/luxir_types.hpp"

namespace luxir::source {

// `map` with the keys of every object in it in byte order, so documents of one
// shape serialize alike and compress better. A Map's keys are unordered on the
// wire and some encoders write them in a different order for each document.
// Duplicate keys keep their relative order: reads take the last one. New nodes
// are allocated in `mr`; the rest is shared with `map`, so the result lives no
// longer than either.
api::Map sortKeys(const api::Map& map, std::pmr::memory_resource& mr);

}  // namespace luxir::source
