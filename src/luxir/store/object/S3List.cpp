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

bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

void skipSpace(std::string_view& xml) {
  while (!xml.empty() && isSpace(xml[0])) xml.remove_prefix(1);
}

// Removes a name of ASCII letters, digits and the marks that S3 uses in names. Empty where none starts.
std::string_view takeName(std::string_view& xml) {
  auto first = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' || c == ':'; };
  size_t size = 0;
  if (!xml.empty() && first(xml[0])) {
    auto later = [&](char c) { return first(c) || (c >= '0' && c <= '9') || c == '-' || c == '.'; };
    for (size = 1; size < xml.size() && later(xml[size]); ++size) {}
  }
  auto name = xml.substr(0, size);
  xml.remove_prefix(size);
  return name;
}

// Character data as XML 1.0 allows it without a DTD: no control character but tab and line ends, and every &
// begins one of the five references that need no declaration or the number of a character that XML allows.
bool characterData(std::string_view text) {
  while (!text.empty()) {
    auto c = (unsigned char)text[0];
    text.remove_prefix(1);
    if (c < 0x20 && !isSpace((char)c)) return false;
    if (c != '&') continue;
    auto end = text.find(';');
    if (end == text.npos) return false;
    auto entity = text.substr(0, end);
    text.remove_prefix(end + 1);
    if (!entity.starts_with('#')) {
      if (entity != "amp" && entity != "lt" && entity != "gt" && entity != "quot" && entity != "apos") return false;
      continue;
    }
    bool hex = entity.starts_with("#x");
    auto digits = entity.substr(hex ? 2 : 1);
    if (digits.empty()) return false;
    uint32_t value = 0;
    for (char digit : digits) {
      uint32_t d = digit >= '0' && digit <= '9' ? (uint32_t)(digit - '0')
          : hex && digit >= 'a' && digit <= 'f' ? (uint32_t)(digit - 'a' + 10)
          : hex && digit >= 'A' && digit <= 'F' ? (uint32_t)(digit - 'A' + 10) : 16;
      if (d == 16) return false;
      value = std::min<uint32_t>(value * (hex ? 16 : 10) + d, 0x110000);  // Past the last character, and it stays there.
    }
    bool allowed = value == 0x9 || value == 0xA || value == 0xD || (value >= 0x20 && value <= 0xD7FF) ||
        (value >= 0xE000 && value <= 0xFFFD) || (value >= 0x10000 && value <= 0x10FFFF);
    if (!allowed) return false;
  }
  return true;
}

// Takes = and a quoted value, which is character data without a tag in it.
bool takeValue(std::string_view& xml, std::string_view& value) {
  skipSpace(xml);
  if (!xml.starts_with('=')) return false;
  xml.remove_prefix(1);
  skipSpace(xml);
  if (xml.empty() || (xml[0] != '"' && xml[0] != '\'')) return false;
  auto end = xml.find(xml[0], 1);
  if (end == xml.npos) return false;
  value = xml.substr(1, end - 1);
  xml.remove_prefix(end + 1);
  return !value.contains('<') && characterData(value);
}

// Removes the XML declaration, if the text starts with one: a version 1.x, then an encoding and a standalone
// flag where present, in that order and nothing else. False for one written another way, and for any other
// processing instruction, a style sheet's included: its name only begins with xml.
bool takeDeclaration(std::string_view& xml) {
  if (!xml.starts_with("<?")) return true;
  xml.remove_prefix(2);
  if (takeName(xml) != "xml") return false;
  int last = -1;  // Of version, encoding and standalone, the one read last.
  while (true) {
    bool spaced = !xml.empty() && isSpace(xml[0]);
    skipSpace(xml);
    if (xml.starts_with("?>")) break;
    auto name = takeName(xml);
    std::string_view value;
    if (!spaced || !takeValue(xml, value)) return false;
    int field = name == "version" ? 0 : name == "encoding" ? 1 : name == "standalone" ? 2 : -1;
    if (field <= last || (last < 0 && field != 0)) return false;
    last = field;
    if (field == 0) {
      if (!value.starts_with("1.") || value.size() < 3 || value.find_first_not_of("0123456789", 2) != value.npos) return false;
    } else if (field == 1) {
      auto rest = value;
      if (takeName(rest).empty() || !rest.empty() || value.contains(':') || value[0] == '_') return false;
    } else if (value != "yes" && value != "no") {
      return false;
    }
  }
  xml.remove_prefix(2);
  return last >= 0;
}

// An element whose every tag was read, its own and those of everything inside it.
struct Checked {
  std::string_view name;
  std::string_view content;  // Between the start tag and the end tag.
  bool text = true;          // The content holds no element.
};

struct CheckedError {
  Checked code;
  Checked region;
  bool duplicateRegion = false; // Discard the hint without invalidating the Code.
};

// Takes one element from the front of `xml`, as plain XML: tags with names and quoted attributes, each start
// tag closed by its end tag in order, character data with references between them. A comment, a CDATA
// section, a processing instruction and nesting past a few levels are refused, which no field that S3 writes
// in an Error needs. With `fields`, capture direct Error children and refuse a second Code.
bool checkedElement(std::string_view& xml, int depth, Checked& element, CheckedError* fields = nullptr) {
  if (depth > 4 || !xml.starts_with('<')) return false;
  xml.remove_prefix(1);
  element = {};
  element.name = takeName(xml);
  if (element.name.empty()) return false;
  while (true) {
    bool spaced = !xml.empty() && isSpace(xml[0]);
    skipSpace(xml);
    if (xml.empty()) return false;
    if (xml[0] == '>' || xml[0] == '/') break;
    std::string_view value;
    if (!spaced || takeName(xml).empty() || !takeValue(xml, value)) return false;
  }
  if (xml[0] == '/') {
    if (!xml.starts_with("/>")) return false;
    xml.remove_prefix(2);
    return true;
  }
  xml.remove_prefix(1);
  auto begin = xml.data();
  while (true) {
    auto markup = xml.find('<');
    if (markup == xml.npos || !characterData(xml.substr(0, markup))) return false;
    xml.remove_prefix(markup);
    if (xml.starts_with("</")) break;
    Checked child;
    if (!checkedElement(xml, depth + 1, child)) return false;
    element.text = false;
    if (fields && child.name == "Code") {
      if (!fields->code.name.empty()) return false;
      fields->code = child;
    } else if (fields && child.name == "Region") {
      fields->duplicateRegion |= !fields->region.name.empty();
      fields->region = child;
    }
  }
  element.content = std::string_view(begin, (size_t)(xml.data() - begin));
  xml.remove_prefix(2);
  if (takeName(xml) != element.name) return false;
  skipSpace(xml);
  if (!xml.starts_with('>')) return false;
  xml.remove_prefix(1);
  return true;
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
  constexpr std::string_view root = "<Error";
  return xml.starts_with(root) && xml.size() > root.size() && (xml[root.size()] == '>' || isSpace(xml[root.size()]));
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

ErrorFields wholeError(std::string_view xml) noexcept {
  xml = trim(xml);
  if (!takeDeclaration(xml)) return {};
  skipSpace(xml);
  Checked root;
  CheckedError fields;
  if (!checkedElement(xml, 0, root, &fields) || root.name != "Error" || !trim(xml).empty()) return {};
  auto plain = [](const Checked& field) {
    auto text = trim(field.content);
    return field.text && !text.contains('&') ? text : std::string_view();
  };
  auto code = plain(fields.code);
  if (code.empty()) return {};
  return {code, fields.duplicateRegion ? std::string_view() : plain(fields.region)};
}

} // namespace luxir::s3
