// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/object/S3ObjectStore.h"

namespace luxir::test {

class S3TestAccess {
public:
  static ObjectStore::Page list(S3ObjectStore& store, std::string_view prefix, char delimiter,
                                std::optional<std::string_view> token, uint32_t max) {
    return store.listPage(prefix, delimiter, token, max);
  }

  // The fixture prefix uses only URL-safe characters and slashes.
  static bool noMultipartUploads(S3ObjectStore& store, std::string_view prefix) {
    auto query = "?uploads&prefix=" + std::string(prefix);
    auto reply = store.control({.op = S3ObjectStore::Operation::LIST, .key = "", .limit = 1 << 20, .query = query});
    return reply && reply->bytes.contains("<ListMultipartUploadsResult") && !reply->bytes.contains("<Upload>") &&
        !reply->bytes.contains("<IsTruncated>true</IsTruncated>");
  }
};

} // namespace luxir::test
