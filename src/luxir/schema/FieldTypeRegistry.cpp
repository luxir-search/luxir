// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/schema/FieldTypeRegistry.h"

#include <algorithm>
#include <stdexcept>

#include <glaze/glaze.hpp>

#include "luxir/api/build.h"
#include "luxir/schema/Schema.h"

namespace luxir {

namespace {

bool validName(std::string_view name) {
  return !name.empty() && std::ranges::all_of(name, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
  });
}

std::string joined(std::span<const std::string> names) {
  std::string out;
  for (const auto& name : names) {
    if (!out.empty()) out += ", ";
    out += name;
  }
  return out.empty() ? std::string("none") : out;
}

// A declaration error: the type's author fixes it, but it surfaces when a
// schema first names the type.
void checkDeclaration(std::string_view name, const PluginFieldType& type) {
  auto fail = [&](const std::string& what) {
    throw std::invalid_argument("field type '" + std::string(name) + "': " + what);
  };
  if (type.outputs.empty()) fail("declares no outputs");
  auto declared = [&](std::string_view label) {
    return std::ranges::any_of(type.outputs, [&](const PluginOutput& o) { return o.label == label; });
  };
  for (size_t i = 0; i < type.outputs.size(); i++) {
    const auto& output = type.outputs[i];
    if (!Schema::validDeclaredVariantLabel(output.label)) {
      fail("invalid output label '" + output.label + "'" +
          (output.label.ends_with('_') ? ". Trailing underscores are reserved for generated fields" : ""));
    }
    for (size_t j = 0; j < i; j++) {
      if (type.outputs[j].label == output.label) fail("output '" + output.label + "' is declared twice");
    }
    if (output.access == OutputAccess::PRIVATE && output.retrievable) {
      fail("output '" + output.label + "' is private, so it cannot be retrievable");
    }
  }
  const auto& b = type.bindings;
  for (const auto* label : {&b.search, &b.value, &b.sort, &b.exists, &b.primary}) {
    if (!label->empty() && !declared(*label)) fail("binding names undeclared output '" + *label + "'");
  }
  for (const auto& label : type.projects) {
    if (!declared(label)) fail("project() reads undeclared output '" + label + "'");
  }
}

}  // namespace

std::string FieldTypeIdentity::json() const {
  glz::generic_sorted_u64 value;
  value["name"] = type;
  glz::generic_sorted_u64 parsed;
  if (glz::read_json(parsed, params) || !parsed.is_object()) {
    throw std::logic_error("field type identity params are not a JSON object: " + params);
  }
  value["params"] = std::move(parsed);
  value["version"] = (uint64_t)version;
  std::string out;
  if (glz::write_json(value, out)) throw std::runtime_error("Cannot serialize field type identity");
  return out;
}

std::optional<FieldTypeIdentity> FieldTypeIdentity::parse(std::string_view json) {
  glz::generic_sorted_u64 value;
  if (glz::read_json(value, json) || !value.is_object()) return std::nullopt;
  auto& object = value.get_object();
  auto name = object.find("name");
  auto params = object.find("params");
  auto version = object.find("version");
  if (name == object.end() || !name->second.is_string() || params == object.end() || !params->second.is_object()
      || version == object.end() || !version->second.is_number()) {
    return std::nullopt;
  }
  FieldTypeIdentity identity;
  identity.type = name->second.get_string();
  if (glz::write_json(params->second, identity.params)) return std::nullopt;
  identity.version = (uint32_t)version->second.as<uint64_t>();
  return identity;
}

size_t PluginFieldType::slot(std::string_view label) const {
  for (size_t i = 0; i < outputs.size(); i++) {
    if (outputs[i].label == label) return i;
  }
  throw std::logic_error("field type has no output '" + std::string(label) + "'");
}

bool builtinFieldTypeName(std::string_view name) {
  // Read through the dialect, so the names are the enum's whatever it holds.
  std::string json = "\"" + std::string(name) + "\"";
  std::pmr::monotonic_buffer_resource arena;
  api::FieldDef def;
  return validName(name) && api::read_json(def, json, arena) && def.type.has_value();
}

FieldTypeRegistry& FieldTypeRegistry::global() {
  static FieldTypeRegistry instance;
  return instance;
}

void FieldTypeRegistry::add(std::string name, Maker maker) {
  if (isFrozen) throw std::logic_error("field type registry is frozen; field types must be added during startup");
  if (!validName(name)) throw std::invalid_argument("invalid field type name '" + name + "'; use [a-z0-9_]+");
  if (builtinFieldTypeName(name)) throw std::invalid_argument("field type name '" + name + "' is a built-in type");
  if (!maker) throw std::invalid_argument("field type '" + name + "' has no maker");
  if (makers.contains(name)) throw std::invalid_argument("duplicate field type '" + name + "'");
  makers.emplace(std::move(name), std::move(maker));
}

std::shared_ptr<const RegisteredFieldType> FieldTypeRegistry::make(const api::AnalyzerComponent& def) const {
  std::string name(def.name);
  auto it = makers.find(name);
  if (it == makers.end()) {
    auto registered = names();
    throw std::invalid_argument((name.empty() ? std::string("plugin field type has no name")
                                              : "unknown field type '" + name + "'") +
                                "; registered plugin field types: " + joined(registered));
  }
  ParamReader params("field type '" + name + "'", def.params);
  auto type = it->second(FieldTypeContext{params});
  if (!type) throw std::invalid_argument("field type '" + name + "' made no type");
  params.rejectUnknown();
  checkDeclaration(name, *type);

  FieldTypeIdentity identity;
  identity.type = name;
  identity.version = type->version();
  std::string canonical = type->canonicalParams();
  glz::generic_sorted_u64 sorted;
  if (canonical.empty()) {
    // The authored params with their keys sorted, at every depth.
    api::AnalyzerComponent authored;
    authored.name = "x";
    authored.params = def.params;
    std::string json;
    if (!api::write_json(authored, json)) throw std::runtime_error("Cannot serialize field type params");
    glz::generic_sorted_u64 value;
    if (glz::read_json(value, json)) throw std::runtime_error("Cannot canonicalize field type params");
    // Without params the component writes as its bare name.
    if (value.is_object()) {
      sorted = value["params"];
    } else {
      sorted = glz::generic_sorted_u64::object_t{};
    }
  } else if (glz::read_json(sorted, canonical) || !sorted.is_object()) {
    throw std::invalid_argument("field type '" + name + "': canonicalParams() is not a JSON object: " + canonical);
  }
  if (glz::write_json(sorted, identity.params)) throw std::runtime_error("Cannot serialize field type params");
  return std::make_shared<const RegisteredFieldType>(std::move(name), std::move(identity), std::move(type));
}

std::vector<std::string> FieldTypeRegistry::names() const {
  std::vector<std::string> out;
  out.reserve(makers.size());
  for (const auto& entry : makers) out.push_back(entry.first);
  return out;
}

OutputSink::OutputSink(const RegisteredFieldType& owner, std::span<FieldType* const> outputs)
    : owner(owner), outputs(outputs), entries(outputs.size()) {}

OutputSink::Slot& OutputSink::take(size_t slot, std::string_view call, bool one) {
  if (slot >= entries.size()) {
    throw std::logic_error("field type '" + owner.name + "': " + std::string(call) + "() on output " +
                           std::to_string(slot) + " of " + std::to_string(entries.size()));
  }
  auto& entry = entries[slot];
  if (one && !outputs[slot]->multiValued() && !entry.empty()) {
    throw std::invalid_argument("output '" + owner.type->outputs[slot].label +
                                "' is single-valued but received multiple values");
  }
  return entry;
}

void OutputSink::add(size_t slot, const api::Val& value) {
  if (value.isNull()) return;
  auto& entry = take(slot, "add", true);
  if (outputs[slot]->type() == FieldType::GEO_POINT) {
    throw std::logic_error("field type '" + owner.name + "': output '" + owner.type->outputs[slot].label +
                           "' is a geo point; use point()");
  }
  if (!entry.tokens.empty()) {
    throw std::logic_error("field type '" + owner.name + "': values and tokens on one output");
  }
  entry.values.push_back(value);
}

void OutputSink::add(size_t slot, std::string_view value) {
  api::Val val;
  val.kind = api::build::arenaStr(memory, value);
  add(slot, val);
}

void OutputSink::add(size_t slot, int64_t value) {
  api::Val val;
  val.kind = value;
  add(slot, val);
}

void OutputSink::add(size_t slot, double value) {
  api::Val val;
  val.kind = value;
  add(slot, val);
}

void OutputSink::point(size_t slot, double latitude, double longitude) {
  auto& entry = take(slot, "point", true);
  if (outputs[slot]->type() != FieldType::GEO_POINT) {
    throw std::logic_error("field type '" + owner.name + "': point() on output '" + owner.type->outputs[slot].label +
                           "', which is not a geo point");
  }
  geo::checkLatitude(latitude);
  geo::checkLongitude(longitude);
  entry.points.push_back({latitude, longitude});
}

void OutputSink::tokens(size_t slot, std::span<const PluginToken> tokens) {
  // Tokens make up one value, so a single-valued output takes any number.
  auto& entry = take(slot, "tokens", false);
  const auto& label = owner.type->outputs[slot].label;
  if (outputs[slot]->type() != FieldType::TEXT || !outputs[slot]->hasPositions()) {
    throw std::logic_error("field type '" + owner.name + "': tokens() on output '" + label +
                           "', which is not text with positions");
  }
  if (!entry.values.empty()) throw std::logic_error("field type '" + owner.name + "': values and tokens on one output");
  for (const auto& token : tokens) {
    if (token.position < 0 || (!entry.tokens.empty() && token.position < entry.tokens.back().position)) {
      throw std::logic_error("field type '" + owner.name + "': token positions on output '" + label +
                             "' must be >= 0 and non-decreasing");
    }
    entry.tokens.push_back({api::build::arenaStr(memory, token.term), token.position});
  }
}

void OutputSink::clear() {
  for (auto& entry : entries) {
    entry.values.clear();
    entry.points.clear();
    entry.tokens.clear();
  }
  memory.release();
}

size_t OutputSink::retainedBytes() const {
  size_t bytes = 0;
  for (const auto& entry : entries) {
    bytes += entry.values.capacity() * sizeof(api::Val) + entry.points.capacity() * sizeof(GeoPoint) +
             entry.tokens.capacity() * sizeof(PluginToken);
  }
  return bytes;
}

const PluginFieldType* pluginTypeOf(const ResolvedFieldHandle& field) {
  if (!field.owner || !field.owner->plugin || !field.owner->plugin->registered) return nullptr;
  return field.owner->plugin->registered->type.get();
}

}  // namespace luxir
