// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "Schema.h"
#include "luxir/schema/GeneratedFieldName.h"
#include <set>
#include "luxir/api/build.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/api/padded_input.h"
#include "luxir/query/Synonyms.h"
#include "luxir/util/log.h"
#include <algorithm>

namespace luxir {

std::shared_ptr<Schema> Schema::withHistory(SchemaBinding binding, const Schema* previous) const {
  auto copy = std::make_shared<Schema>(*this);
  copy->binding = std::move(binding);
  copy->gen_ = copy->binding.generation();
  copy->file = {};
  copy->inheritIntroductions(previous);
  copy->inheritPluginIdentities(previous);
  return copy;
}

namespace {

// Whether a representation's signature changed only in its plugin type's
// identity, to one that reads the data of the old.
bool readsPluginData(const PluginField* plugin, const FieldSignature& old, const FieldSignature& current) {
  if (!plugin || !plugin->registered) return false;
  auto before = old.properties.find("plugin_type");
  if (before == old.properties.end() || !current.properties.contains("plugin_type")) return false;
  auto a = old.properties, b = current.properties;
  a.erase("plugin_type");
  b.erase("plugin_type");
  if (a != b) return false;
  auto identity = FieldTypeIdentity::parse(before->second);
  return identity && plugin->registered->accepts(*identity);
}

}  // namespace

FieldSignatures Schema::signatures(bool includeTemplates) const {
  FieldSignatures result;
  for (const auto& [name, type] : fieldTypeMap) {
    // Stored resources are not fields: each segment records the codec and
    // chunk limits it was written with, so changing them must not start a new
    // introduction for the fields stored there.
    if (dynamic_cast<StoredFieldType*>(type.get()) || type->isDerived()) continue;
    if (type->isAbstract() && !includeTemplates) continue;
    auto& primary = result.emplace(name, FieldSignature(name, *type)).first->second;
    auto it = logicalFields.find(name);
    if (it != logicalFields.end() && it->second->primary == type) {
      // What an output holds depends on its type's definition.
      const auto* plugin = it->second->plugin.get();
      std::string identity = plugin && plugin->registered ? plugin->registered->identity.json() : std::string();
      if (!identity.empty() && !plugin->builtinPrimary) primary.properties["plugin_type"] = identity;
      for (const auto& [label, variant] : it->second->variants) {
        std::string physicalName = name + "__" + label;
        auto& signature = result.emplace(physicalName, FieldSignature(physicalName, *variant)).first->second;
        if (variant->isPluginOutput()) signature.properties["plugin_type"] = identity;
      }
    }
  }
  return result;
}

api::SchemaVersion Schema::introductionVersion(std::string_view physicalName) const {
  auto it = introducedGen.find(physicalName);
  if (it != introducedGen.end()) return it->second;
  auto* type = getFieldTypePtr(physicalName);
  if (type) {
    it = introducedGen.find(type->name());
    if (it != introducedGen.end()) return it->second;
  }
  return binding.version;
}

void Schema::inheritIntroductions(const Schema* previous) {
  introducedGen.clear();
  auto current = signatures(true);
  auto before = previous ? previous->signatures(true) : FieldSignatures{};
  for (const auto& [name, signature] : current) {
    auto gen = binding.version;
    if (previous) {
      auto old = before.find(name);
      auto* type = previous->getFieldTypePtr(name);
      // A concrete declaration may replace a compatible template instance.
      if (old != before.end()) {
        auto split = labelSplit(name);
        auto root = findRoot(name.substr(0, split == std::string::npos ? name.size() : split));
        if (old->second.properties == signature.properties
            || readsPluginData(root.owner ? root.owner->plugin.get() : nullptr, old->second, signature)) {
          gen = previous->introductionVersion(name);
        }
      } else if (type && FieldSignature(name, *type).properties == signature.properties) {
        gen = previous->introductionVersion(name);
      }
    }
    introducedGen.emplace(name, gen);
  }
  if (!previous) return;
  auto definition = [](const Schema& schema, const FieldSignatures& signatures, std::string_view name) {
    auto it = signatures.find(name);
    auto* type = it == signatures.end() ? schema.getFieldTypePtr(name) : nullptr;
    if (type) it = signatures.find(type->name());
    return it == signatures.end() ? nullptr : &it->second;
  };
  auto inherit = [&](const std::string& name) {
    if (introducedGen.contains(name)) return;
    const auto* now = definition(*this, current, name);
    if (!now) {
      // It stays known, as it can get one again, from a template that may be older.
      introducedGen.emplace(name, previous->introductionVersion(name));
      return;
    }
    // A field that is no longer declared can have the definition of a template from here on,
    // which may be older than the field's last one.
    const auto* old = definition(*previous, before, name);
    auto root = findRoot(std::string_view(name).substr(0, labelSplit(name)));
    bool same = old && (old->properties == now->properties
                        || readsPluginData(root.owner ? root.owner->plugin.get() : nullptr, *old, *now));
    auto version = same ? previous->introductionVersion(name) : binding.version;
    if (version != introductionVersion(name)) introducedGen.emplace(name, version);
  };
  for (const auto& [name, _] : previous->introducedGen) {
    if (introducedGen.contains(name)) continue;
    inherit(name);
    // The template can have variants that the field did not have.
    auto owner = findRoot(name).owner;
    if (owner) for (const auto& [label, _] : owner->variants) inherit(name + "__" + label);
  }
}

void Schema::inheritPluginIdentities(const Schema* previous) {
  for (auto& [name, identities] : pluginIdentities) identities.resize(std::min<size_t>(identities.size(), 1));
  if (!previous) return;
  for (const auto& [name, before] : previous->pluginIdentities) {
    const auto* plugin = pluginField(name);
    if (!plugin) continue;  // the field went; nothing reads its outputs
    if (!plugin->registered) {
      pluginIdentities[name] = before;  // unavailable: keep what its data was written with
      continue;
    }
    const auto* earlier = previous->pluginField(name);
    bool refuses = std::ranges::any_of(before, [&](const auto& identity) {
      return !plugin->registered->accepts(identity);
    });
    if (refuses && earlier && !earlier->registered) {
      // Left unavailable on load because its type refused what the field
      // holds; an unrelated change does not make that data readable.
      disablePluginField(name, earlier->unavailable);
      pluginIdentities[name] = before;
      continue;
    }
    // Otherwise the writer refused the change if published segments hold
    // data the new definition does not read.
    auto& identities = pluginIdentities[name];
    for (const auto& identity : before) {
      if (std::ranges::find(identities, identity) == identities.end() && plugin->registered->accepts(identity)) {
        identities.push_back(identity);
      }
    }
  }
}

api::SchemaInfo Schema::storedInfo(std::pmr::memory_resource& arena) const {
  api::SchemaInfo info;
  info.source_def = std::as_bytes(std::span(sourceDef_.data(), sourceDef_.size()));
  auto* introductions = api::build::allocArray(info.introduced, introducedGen.size(), arena);
  size_t i = 0;
  for (const auto& [name, gen] : introducedGen) introductions[i++] = {name, gen};
  size_t count = 0;
  for (const auto& [name, identities] : pluginIdentities) count += identities.size();
  auto* plugins = api::build::allocArray(info.plugin_fields, count, arena);
  i = 0;
  for (const auto& [name, identities] : pluginIdentities) {
    for (const auto& identity : identities) {
      plugins[i++] = {api::build::arenaStr(arena, name), api::build::arenaStr(arena, identity.json())};
    }
  }
  return info;
}

std::shared_ptr<Schema> Schema::fromStored(const api::SchemaInfo& info, SchemaBinding binding) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  if (!api::decode(def, api::copyToPaddedInput(info.source_def, arena), arena)) {
    throw std::runtime_error("Cannot decode stored schema definition");
  }
  auto schema = compile(def, nullptr, InvalidStopWords::WARN_AND_DROP);
  schema->binding = std::move(binding);
  schema->gen_ = schema->binding.generation();
  for (const auto& [name, gen] : info.introduced) schema->introducedGen.emplace(name, gen);
  // Each plugin field's type must read every definition its data may hold,
  // or the field loads without it, as without a registered type.
  std::map<std::string, std::vector<FieldTypeIdentity>, std::less<>> stored;
  for (const auto& entry : info.plugin_fields) {
    auto identity = FieldTypeIdentity::parse(entry.identity);
    if (!identity) throw std::runtime_error("Invalid stored plugin field identity: " + std::string(entry.identity));
    stored[std::string(entry.field)].push_back(std::move(*identity));
  }
  for (auto& [name, identities] : stored) {
    const auto* plugin = schema->pluginField(name);
    if (!plugin) continue;
    if (plugin->registered) {
      auto refused = std::ranges::find_if(identities, [&](const auto& identity) {
        return !plugin->registered->accepts(identity);
      });
      if (refused != identities.end()) {
        auto reason = "field type '" + plugin->typeName + "' " + plugin->registered->identity.json() +
                      " does not read data written by " + refused->json();
        LOG_WARN("Field '{}' is unavailable: {}", name, reason);
        schema->disablePluginField(name, reason);
      }
    }
    auto& kept = schema->pluginIdentities[name];
    if (!schema->pluginField(name)->registered) {
      kept = identities;
      continue;
    }
    for (const auto& identity : identities) {
      if (std::ranges::find(kept, identity) == kept.end()) kept.push_back(identity);
    }
  }
  return schema;
}

// Payload estimate, not allocator/RSS accounting. Shared field/analyzer objects
// are counted once within a schema, conservatively once per schema version.
// Factory-private resources and container allocator overhead are excluded.
size_t Schema::estimatedBytes() const {
  size_t bytes = sizeof(*this) + sourceDef_.capacity() + file.name.capacity()
      + binding.scope.capacity() + binding.name.capacity();
  bytes += fieldTypeMap.bucket_count() * sizeof(map_type::value_type);
  bytes += logicalFields.bucket_count() * sizeof(logical_map::value_type);
  // The objects shared by these maps charge their own storage once.
  for (const auto& [name, set] : synonymSets) {
    bytes += sizeof(decltype(synonymSets)::value_type) + 3 * sizeof(void*) + name.capacity();
  }
  for (const auto& [name, encoded] : searchSettings)
    bytes += sizeof(decltype(searchSettings)::value_type) + 3 * sizeof(void*) + name.capacity() + encoded.capacity();
  for (const auto& [name, version] : introducedGen)
    bytes += sizeof(decltype(introducedGen)::value_type) + 3 * sizeof(void*) + name.capacity();
  std::set<const FieldType*> types;
  std::set<const Analyzer*> analyzers;
  auto field = [&](const std::shared_ptr<FieldType>& type) {
    if (!types.insert(type.get()).second) return;
    // The largest concrete type bounds the fixed part, without adding a
    // virtual accounting method to every field implementation.
    bytes += std::max({sizeof(TextFieldType), sizeof(StrFieldType), sizeof(IntFieldType), sizeof(FloatFieldType),
        sizeof(DoubleFieldType), sizeof(DateFieldType), sizeof(GeoPointFieldType), sizeof(IdFieldType),
        sizeof(VectorFieldType), sizeof(StoredFieldType)})
        + type->name_.capacity() + type->storedResource_.capacity();
    if (auto* text = dynamic_cast<TextFieldType*>(type.get())) analyzers.insert(text->analyzer_.get());
    if (auto* str = dynamic_cast<StrFieldType*>(type.get()); str && str->normalizer) analyzers.insert(str->normalizer.get());
  };
  for (const auto& [name, type] : fieldTypeMap) { bytes += name.capacity(); field(type); }
  for (const auto& [name, logical] : logicalFields) {
    bytes += name.capacity() + sizeof(LogicalField) + logical->name.capacity()
        + logical->search.capacity() + logical->value.capacity();
    field(logical->primary);
    for (const auto& [label, type] : logical->variants) {
      bytes += sizeof(decltype(logical->variants)::value_type) + 3 * sizeof(void*) + label.capacity();
      field(type);
    }
  }
  for (const auto* analyzer : analyzers) if (analyzer) {
    bytes += sizeof(Analyzer) + analyzer->canonical.capacity() + analyzer->presetName.capacity()
        + analyzer->filters.capacity() * sizeof(void*) + analyzer->charFilters.capacity() * sizeof(void*);
  }
  return bytes;
}

} // namespace luxir
