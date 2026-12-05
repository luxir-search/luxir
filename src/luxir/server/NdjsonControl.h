// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/api/luxir_types.hpp"

namespace luxir {

// The "_name_" meta/control key namespace, shared by classifyStreamControl and
// the inline-decoding sniff (mayBeStreamControl).
inline bool isControlKeyShape(std::string_view key) {
  return key.size() >= 2 && key.front() == '_' && key.back() == '_';
}
inline bool isReservedControlKey(std::string_view key) {
  return key == "_header_" || key == "_update_" || key == "_end_";
}

enum class NdjsonControl { DOCUMENT, EMPTY, HEADER, UPDATE, END, UNKNOWN };

inline NdjsonControl classifyStreamControl(const api::Map& map) {
  if (map.fields.empty()) return NdjsonControl::EMPTY;
  if (map.fields.size() != 1) return NdjsonControl::DOCUMENT;
  const auto& [key, value] = map.fields.front();
  if (key == "_header_") return NdjsonControl::HEADER;
  if (key == "_update_") return NdjsonControl::UPDATE;
  if (key == "_end_") return NdjsonControl::END;
  if (isControlKeyShape(key) && std::holds_alternative<api::Map>(value->kind)) return NdjsonControl::UNKNOWN;
  return NdjsonControl::DOCUMENT;
}

// classifyStreamControl acts only on `{}` or a sole "_name_" key that is
// reserved or carries an object.  So a record that opens as an object whose
// first key is not "_name_"-shaped, or is an unreserved "_name_" with a
// non-object value, is a document and can skip inline decoding.  Anything
// else - including an escaped first key, an empty object, a non-object or
// garbage - is decoded inline, which also keeps the immediate error for
// input that is not an object at all.
inline bool mayBeStreamControl(std::string_view record) {
  auto skipSpace = [record](std::size_t i) {
    while (i < record.size() && (record[i] == ' ' || record[i] == '\t' || record[i] == '\n' || record[i] == '\r')) i++;
    return i;
  };
  std::size_t i = skipSpace(0);
  if (i == record.size() || record[i] != '{') return true;
  i = skipSpace(i + 1);
  if (i == record.size() || record[i] != '"') return true;
  std::size_t end = record.find_first_of("\"\\", i + 1);
  if (end == std::string_view::npos || record[end] == '\\') return true;
  std::string_view key = record.substr(i + 1, end - i - 1);
  if (!isControlKeyShape(key)) return false;
  if (isReservedControlKey(key)) return true;
  i = skipSpace(end + 1);
  if (i == record.size() || record[i] != ':') return true;
  i = skipSpace(i + 1);
  return i == record.size() || record[i] == '{';
}


} // namespace luxir
