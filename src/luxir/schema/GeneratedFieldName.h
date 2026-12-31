// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>

namespace luxir {

inline bool isGeneratedLabel(std::string_view label) { return label.ends_with('_'); }

inline bool isGeneratedField(std::string_view name) {
  return isGeneratedLabel(name) && name.contains("__");
}

// Where the "__" before a field's label starts, or npos. A field name can end in '_' and a label
// starts with a letter: "title___en" is label "en" of "title_". The label of "title__en__endpos_"
// is "en__endpos_".
inline size_t labelSplit(std::string_view name) {
  auto split = name.find("__");
  if (split != name.npos) while (split + 2 < name.size() && name[split + 2] == '_') ++split;
  return split;
}

// The stored field that a generated field belongs to, itself a variant or not.
inline std::string_view generatedFieldParent(std::string_view name) { return name.substr(0, name.rfind("__")); }

inline std::string generatedFieldName(std::string_view parent, std::string_view kind) {
  return std::string(parent).append("__").append(kind).append("_");
}

inline std::string valueEndsName(std::string_view parent) { return generatedFieldName(parent, "endpos"); }
inline std::string commonGramName(std::string_view parent) { return generatedFieldName(parent, "cgram"); }

} // namespace luxir
