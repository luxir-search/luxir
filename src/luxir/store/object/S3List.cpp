// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "S3List.h"

#include <charconv>

namespace luxir::s3 {
namespace {

[[noreturn]] void badList() {
  throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "invalid S3 XML response");
}

std::string_view trim(std::string_view s) {
  auto first = s.find_first_not_of(" \t\r\n");
  if (first == s.npos) return {};
  return s.substr(first, s.find_last_not_of(" \t\r\n") + 1 - first);
}

std::string_view skipDeclaration(std::string_view xml) {
  xml = trim(xml);
  if (!xml.starts_with("<?xml")) return xml;
  auto end = xml.find("?>");
  if (end == xml.npos) return {};
  return trim(xml.substr(end + 2));
}

// A bounded ListObjectsV2 envelope. Keys and common prefixes arrive URL encoded.
// Only scalar text and ordinary AWS XML elements are needed here.
struct Element {
  std::string_view name;
  std::string_view text;
};

Element take(std::string_view& xml) {
  xml = trim(xml);
  auto end = xml.find('>');
  if (end == xml.npos || !xml.starts_with('<')) badList();
  auto tag = xml.substr(1, end - 1);
  auto name = tag.substr(0, tag.find_first_of(" \t\r\n/"));
  if (name.empty() || name.starts_with('!') || name.starts_with('?')) badList();
  xml.remove_prefix(end + 1);
  if (tag.ends_with('/')) return {name, {}};
  auto closing = "</" + std::string(name) + '>';
  auto close = xml.find(closing);
  if (close == xml.npos) badList();
  auto text = xml.substr(0, close);
  xml.remove_prefix(close + closing.size());
  return {name, text};
}

std::string textOf(std::string_view text) {
  std::string result;
  while (!text.empty()) {
    auto amp = text.find_first_of("&<");
    result.append(text.substr(0, amp));
    if (amp == text.npos) break;
    if (text[amp] != '&') badList();
    auto end = text.find(';', amp + 1);
    if (end == text.npos) badList();
    auto entity = text.substr(amp + 1, end - amp - 1);
    if (entity == "amp") result += '&';
    else if (entity == "quot") result += '"';
    else if (entity == "apos") result += '\'';
    else if (entity == "lt") result += '<';
    else if (entity == "gt") result += '>';
    else if (entity == "#34" || entity == "#x22") result += '"';
    else if (entity == "#39" || entity == "#x27") result += '\'';
    else badList();
    text.remove_prefix(end + 1);
  }
  return result;
}

std::string decodeKey(std::string_view key) {
  auto encoded = textOf(key);
  std::string decoded;
  for (size_t i = 0; i < encoded.size(); ++i) {
    if (encoded[i] != '%') {
      // VersityGW uses form encoding for spaces. A literal plus is encoded as %2B.
      decoded += encoded[i] == '+' ? ' ' : encoded[i];
      continue;
    }
    if (encoded.size() - i < 3) badList();
    unsigned value = 0;
    auto last = encoded.data() + i + 3;
    auto [ptr, error] = std::from_chars(last - 2, last, value, 16);
    if (error != std::errc() || ptr != last) badList();
    decoded += (char)value;
    i += 2;
  }
  return decoded;
}

std::optional<std::string_view> field(std::string_view xml, std::string_view name) {
  std::optional<std::string_view> found;
  while (!trim(xml).empty()) {
    auto element = take(xml);
    if (element.name != name) continue;
    if (found) badList();
    found = element.text;
  }
  return found;
}

} // namespace

std::string encode(std::string_view bytes, bool keepSlash) {
  constexpr std::string_view hex = "0123456789ABCDEF";
  std::string result;
  result.reserve(bytes.size());
  for (unsigned char c : bytes) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
        c == '-' || c == '_' || c == '.' || c == '~' || (keepSlash && c == '/')) {
      result += (char)c;
    } else {
      result += '%';
      result += hex[c >> 4];
      result += hex[c & 15];
    }
  }
  return result;
}

std::string xmlText(std::string_view text) {
  std::string encoded;
  for (char c : text) {
    switch (c) {
    case '&': encoded += "&amp;"; break;
    case '<': encoded += "&lt;"; break;
    case '>': encoded += "&gt;"; break;
    default: encoded += c; break;
    }
  }
  return encoded;
}

std::string scalar(std::string_view xml, std::string_view envelope, std::string_view name) {
  xml = skipDeclaration(xml);
  auto root = take(xml);
  if (root.name != envelope || !trim(xml).empty()) badList();
  auto value = field(root.text, name);
  if (!value || trim(*value).empty()) badList();
  return textOf(trim(*value));
}

bool isError(std::string_view xml) {
  xml = skipDeclaration(xml);
  return xml.starts_with("<Error>") || xml.starts_with("<Error ");
}

ObjectStore::Page parseList(std::string_view xml) {
  xml = skipDeclaration(xml);
  auto root = take(xml);
  if (root.name != "ListBucketResult" || !trim(xml).empty()) badList();
  auto encoding = field(root.text, "EncodingType");
  auto truncated = field(root.text, "IsTruncated");
  if (encoding != "url" || (truncated != "true" && truncated != "false")) badList();

  ObjectStore::Page page;
  auto token = field(root.text, "NextContinuationToken");
  if (truncated == "true") {
    if (!token || token->empty()) badList();
    page.next = textOf(*token);
  }
  xml = root.text;
  while (!trim(xml).empty()) {
    auto element = take(xml);
    if (element.name == "Contents") {
      auto key = field(element.text, "Key");
      auto size = field(element.text, "Size");
      if (!key || !size || size->empty()) badList();
      uint64_t bytes = 0;
      auto [end, error] = std::from_chars(size->data(), size->data() + size->size(), bytes);
      if (error != std::errc() || end != size->data() + size->size()) badList();
      page.objects.push_back({decodeKey(*key), bytes});
    } else if (element.name == "CommonPrefixes") {
      auto prefix = field(element.text, "Prefix");
      if (!prefix) badList();
      page.prefixes.push_back(decodeKey(*prefix));
    }
  }
  return page;
}

std::string_view errorCode(std::string_view xml) {
  xml = skipDeclaration(xml);
  // Code is an immediate child. Text inside Message and other fields is never used.
  try {
    if (xml.starts_with("<Code>")) return take(xml).text;
    if (!isError(xml)) return {};
    auto header = xml.find('>');
    if (header == xml.npos) return {};
    xml.remove_prefix(header + 1);
    while (!(xml = trim(xml)).empty() && !xml.starts_with("</Error>")) {
      auto element = take(xml);
      if (element.name == "Code") return element.text;
    }
  } catch (const ObjectStoreError&) {
    // A truncated or non-XML error response still has an HTTP status.
  }
  return {};
}

} // namespace luxir::s3
