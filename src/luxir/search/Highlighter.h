// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/search/HitDecorator.h"

namespace luxir {
class FieldResolver;

std::shared_ptr<HitDecorator> makeHighlighter(SearchRequest& req, FieldResolver& fields,
                                               const api::Highlight& spec, const Query* overrideQuery);

} // namespace luxir
