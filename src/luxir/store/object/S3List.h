// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"

namespace luxir::s3 {

std::string encode(std::string_view bytes, bool keepSlash = false);
ObjectStore::Page parseList(std::string_view xml);
// Accepts a bounded prefix of an Error response, which can end after the Code element.
std::string_view errorCode(std::string_view xml);

} // namespace luxir::s3
