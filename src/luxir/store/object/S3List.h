// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"

namespace luxir::s3 {

std::string encode(std::string_view bytes, bool keepSlash = false);
std::string xmlText(std::string_view text);
std::string textOf(std::string_view text); // Decodes one XML text leaf.
std::string scalar(std::string_view xml, std::string_view envelope, std::string_view name);
bool isError(std::string_view xml);
ObjectStore::Page parseList(std::string_view xml);
// Accepts a bounded prefix of an Error response, which can end after the Code element.
std::string_view errorCode(std::string_view xml);
struct ErrorFields {
  std::string_view code;
  std::string_view region; // Empty unless exactly one plain Region was present.
};

// Fields of an Error response that is whole: one Error element with at most an XML declaration before it
// and nothing after it, in which every tag of every field is closed in order and all text is what XML allows
// without a DTD, and which names exactly one Code. Empty for anything else, so a reply that was cut short,
// padded or damaged inside a field decides nothing. This reads the envelope S3 sends, not XML in general:
// element names are ASCII, and invalid UTF-8, a repeated attribute or a literal "]]>" in a field still pass.
ErrorFields wholeError(std::string_view xml) noexcept;

struct StsFields {
  std::string_view accessKey;
  std::string_view secretKey;
  std::string_view sessionToken;
  std::string_view expiration;
  std::string_view arn;
};

// Borrowed fields from a complete STS response. Decode credential leaves separately.
std::optional<StsFields> stsFields(std::string_view xml) noexcept;
std::string_view stsErrorCode(std::string_view xml) noexcept;

} // namespace luxir::s3
