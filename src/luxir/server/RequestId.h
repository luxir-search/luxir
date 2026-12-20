// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

namespace luxir {

// The gRPC call metadata key a client sets to its request id, for calls (and
// messages) that do not carry one in the request message itself.
inline constexpr std::string_view kRequestIdMetadataKey = "x-request-id";

// The longest request id kept from call metadata; the rest is cut.
inline constexpr size_t kMaxMetadataRequestIdBytes = 128;

// A request id taken from call metadata, made safe to log: at most
// kMaxMetadataRequestIdBytes bytes of printable ASCII other than space,
// quotes and backslash. Other bytes are dropped, so a client cannot split a
// log record, forge a field or flood the log with a long value.
inline std::string sanitizeRequestId(std::string_view raw) {
  std::string out;
  out.reserve(std::min(raw.size(), kMaxMetadataRequestIdBytes));
  for (char ch : raw) {
    if (out.size() == kMaxMetadataRequestIdBytes) break;
    auto c = (unsigned char)ch;
    if (c > 0x20 && c < 0x7f && c != '"' && c != '\'' && c != '\\') out.push_back(ch);
  }
  return out;
}

} // namespace luxir
