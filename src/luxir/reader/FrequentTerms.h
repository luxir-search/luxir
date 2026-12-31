// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>

#include "luxir/reader/FieldParts.h"

namespace luxir {

class PostingsReader;
class DecodedFieldRecord;

// The field must have a summary. Entries arrive in local ordinal order.
void forEachFrequentTerm(PostingsReader& reader, const DecodedFieldRecord& field,
                         std::function_ref<void(field_parts::FrequentTerm)> visit);

} // namespace luxir
