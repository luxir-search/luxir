// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/index/SegmentOverlayRegistry.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include <glaze/glaze.hpp>
#include <xxhash.h>

#include "luxir/api/padded_input.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/ReaderErrors.h"

namespace luxir {

namespace {

bool validName(std::string_view name) {
  return !name.empty() && std::ranges::all_of(name, [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; });
}

bool matchesField(std::string_view pattern, std::string_view field) {
  auto star = pattern.find('*');
  if (star == std::string_view::npos) return pattern == field;
  std::string_view head = pattern.substr(0, star);
  std::string_view tail = pattern.substr(star + 1);
  return field.size() >= head.size() + tail.size() && field.starts_with(head) && field.ends_with(tail);
}

// The row's opener for every plugin kind: the kind's open, with invalid bytes
// reported against the segment.
std::shared_ptr<AuxReader> openPluginOverlay(const OverlayKind& row, std::span<const std::shared_ptr<InputFile>> files,
                                             const api::AuxIndexInfo& entry, std::string_view segment,
                                             ReadRound& round) {
  try {
    return row.plugin->open(files, entry, round);
  } catch (const SegmentCorruptError& e) {
    corruptSegment(segment, std::format("overlay '{}' (kind '{}') did not open: {}", entry.name, entry.kind, e.what()));
  }
}

void checkDefinition(const api::SegmentOverlayDef& def) {
  std::string name(def.name);
  if (!validName(def.name)) throw std::invalid_argument("invalid overlay name '" + name + "'; use [a-z0-9_]+");
  if (def.fields.empty()) throw std::invalid_argument("overlay '" + name + "' names no fields");
  if (def.min_docs < 0) throw std::invalid_argument("overlay '" + name + "': min_docs must not be negative");
  for (std::string_view pattern : def.fields) {
    if (pattern.empty() || std::ranges::count(pattern, '*') > 1) {
      throw std::invalid_argument("overlay '" + name + "': bad field pattern '" + std::string(pattern) + "'");
    }
  }
}

// What decides an overlay's content, in one order whatever order the
// definition gives its fields and params: kind, version, fields, params.
std::string definitionHash(const api::SegmentOverlayDef& def, const SegmentOverlayKind& kind) {
  std::vector<std::string_view> fields(def.fields.begin(), def.fields.end());
  std::ranges::sort(fields);
  fields.erase(std::unique(fields.begin(), fields.end()), fields.end());
  api::SegmentOverlayDef content;
  content.kind = def.kind;
  content.fields = fields;
  content.params = def.params;
  std::string json;
  if (!api::write_json(content, json)) throw std::runtime_error("Cannot serialize segment overlay definition");
  // Sorts the params' keys, at every depth.
  glz::generic_sorted_u64 value;
  if (glz::read_json(value, json)) throw std::runtime_error("Cannot canonicalize segment overlay definition");
  // No params and empty params read alike.
  if (def.params.size() == 0) value["params"] = glz::generic_sorted_u64::object_t{};
  if (auto canonical = kind.canonicalParams(); !canonical.empty()) {
    glz::generic_sorted_u64 params;
    if (glz::read_json(params, canonical) || !params.is_object()) {
      throw std::invalid_argument("segment overlay kind '" + std::string(def.kind) +
                                  "': canonicalParams() is not a JSON object: " + canonical);
    }
    value["params"] = std::move(params);
  }
  value["version"] = (uint64_t)kind.version();
  if (glz::write_json(value, json)) throw std::runtime_error("Cannot serialize canonical segment overlay definition");
  return std::format("{:016x}", XXH3_64bits(json.data(), json.size()));
}

}  // namespace

std::string segmentOverlayName(const api::SegmentOverlayDef& def) {
  return std::string(def.kind) + "." + std::string(def.name);
}

SegmentOverlaySpec::SegmentOverlaySpec(const api::SegmentOverlayDef& source, const SegmentOverlayKindInfo& info) {
  std::vector<std::byte> bytes;
  if (!api::encode(source, bytes)) throw std::runtime_error("Failed to serialize SegmentOverlayDef");
  if (!api::decode(def, api::copyToPaddedInput(bytes, arena), arena)) {
    throw std::runtime_error("Failed to parse SegmentOverlayDef");
  }
  checkDefinition(def);
  ParamReader reader("segment overlay '" + std::string(def.name) + "'", def.params);
  kind = info.maker(SegmentOverlayContext{reader});
  reader.rejectUnknown();
  if (!kind) throw std::logic_error("segment overlay maker '" + std::string(def.kind) + "' returned null");
  overlayName = segmentOverlayName(def);
  definitionHash = luxir::definitionHash(def, *kind);
}

std::vector<std::string> SegmentOverlaySpec::resolveFields(PostingsReader& segment) const {
  std::vector<std::string> covered;
  for (int32_t ordinal = 0; ordinal < segment.numFields(); ordinal++) {
    const auto* info = segment.fieldInfo(ordinal);
    if (info == nullptr) continue;
    std::string_view field = (std::string_view)info->name;
    if (std::ranges::any_of(def.fields, [&](std::string_view pattern) { return matchesField(pattern, field); })) {
      covered.emplace_back(field);
    }
  }
  std::ranges::sort(covered);
  return covered;
}

void SegmentOverlayRegistry::add(std::string kind, SegmentOverlayKindInfo info) {
  if (isFrozen) throw std::logic_error("segment overlay registry is frozen; register during startup");
  if (!validName(kind)) throw std::invalid_argument("invalid segment overlay kind '" + kind + "'; use [a-z0-9_]+");
  if (!info.maker || !info.open) throw std::invalid_argument("segment overlay kind '" + kind + "' needs a maker and an opener");
  if (info.termMembership && info.policy != OverlayPolicy::ADVISORY) {
    throw std::invalid_argument("segment overlay kind '" + kind + "' proves terms absent, so it must be ADVISORY");
  }
  if (kinds.contains(kind)) throw std::invalid_argument("duplicate segment overlay kind '" + kind + "'");
  // Overlay names are "<kind>.<name>": a kind that is a built-in kind or the
  // name space of a built-in kind's names (vec.<field>) could collide with them.
  if (overlayKindNameTaken(kind)) {
    throw std::invalid_argument("segment overlay kind '" + kind + "' is taken by a built-in or registered kind");
  }
  auto& [name, stored] = *kinds.emplace(std::move(kind), std::move(info)).first;
  // Only the global registry's kinds are rows of the process-wide kind table:
  // a row points into this map, which another registry does not keep alive.
  if (this != &global()) return;
  try {
    addOverlayKind({name, stored.policy, &openPluginOverlay, nullptr, &stored});
  } catch (...) {
    kinds.erase(name);
    throw;
  }
}

const SegmentOverlayKindInfo* SegmentOverlayRegistry::find(std::string_view kind) const {
  auto found = kinds.find(kind);
  return found == kinds.end() ? nullptr : &found->second;
}

std::shared_ptr<const SegmentOverlaySpec> SegmentOverlayRegistry::make(const api::SegmentOverlayDef& def) const {
  const auto* info = find(def.kind);
  if (!info) {
    std::string valid;
    for (const auto& entry : kinds) valid += (valid.empty() ? "" : ", ") + entry.first;
    throw std::invalid_argument("overlay '" + std::string(def.name) + "': unknown segment overlay kind '" +
                                std::string(def.kind) + "'; valid kinds: " + (valid.empty() ? "none" : valid));
  }
  return std::make_shared<const SegmentOverlaySpec>(def, *info);
}

std::vector<std::string> SegmentOverlayRegistry::names() const {
  std::vector<std::string> result;
  for (const auto& entry : kinds) result.push_back(entry.first);
  return result;
}

SegmentOverlayRegistry& SegmentOverlayRegistry::global() {
  static SegmentOverlayRegistry instance;
  return instance;
}

}  // namespace luxir
