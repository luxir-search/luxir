// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "SchemaCache.h"
#include "luxir/query/Synonyms.h"
#include "luxir/store/Manifest.h"

namespace luxir {

SchemaCache::Key SchemaCache::key(std::string_view incarnation, const SchemaBinding& binding) {
  return {binding.scope, binding.name, binding.version.local ? std::string(incarnation) : std::string{}, binding.version};
}

std::shared_ptr<Schema> SchemaCache::remember(const Key& key, std::shared_ptr<Schema> schema) {
  std::lock_guard lock(mutex);
  if (auto it = entries.find(key); it != entries.end()) {
    if (auto cached = it->second.lock()) {
      if (cached->file != schema->file) throw std::runtime_error("Schema version has different contents");
      return cached;
    }
  }
  struct Held {
    std::shared_ptr<Schema> schema;
    StorageCharge charge;
  };
  auto bytes = schema->estimatedBytes();
  auto tenant = memory->child(schema->binding.scope);
  for (auto& [name, set] : schema->synonymSets) {
    auto content = std::pair(schema->binding.scope, set->identity());
    auto [it, end] = synonymSets.equal_range(content);
    while (it != end) {
      if (auto cached = it->second.lock()) {
        if (cached == set || cached->sameEntries(*set)) {
          set = std::move(cached);
          break;
        }
        ++it;
      } else it = synonymSets.erase(it);
    }
    if (it == end) {
      set->account(tenant);
      synonymSets.emplace_hint(end, std::move(content), set);
    }
  }
  auto held = std::make_shared<Held>(schema, StorageCharge(tenant, bytes));
  auto result = std::shared_ptr<Schema>(held, schema.get());
  entries[key] = result;
  if (++additions >= std::max((size_t)64, entries.size())) {
    std::erase_if(entries, [](const auto& e) { return e.second.expired(); });
    std::erase_if(synonymSets, [](const auto& e) { return e.second.expired(); });
    additions = 0;
  }
  return result;
}

std::shared_ptr<Schema> SchemaCache::load(Directory& dir, const api::IndexInfo& info, bool bound) {
  if (!info.schema) throw std::runtime_error("Missing schema reference");
  SchemaBinding binding(*info.schema);
  // Shared resolution will select the schema's tenant/name directory. This
  // format already carries that binding, but no shared publisher exists yet.
  if (!binding.name.empty() || !binding.version.local || !binding.version.epoch)
    throw std::runtime_error("Unsupported schema reference");
  const auto& desc = info.schema_file;
  if (desc.name != SchemaBinding::fileName(binding.version)) throw std::runtime_error("Invalid schema file reference");
  auto location = key(info.incarnation, binding);
  {
    std::lock_guard lock(mutex);
    if (auto it = entries.find(location); it != entries.end()) {
      if (auto schema = it->second.lock()) {
        if (schema->file.size != desc.size || schema->file.xxh3 != desc.xxh3)
          throw std::runtime_error("Schema version has different contents");
        return schema;
      }
    }
  }
  auto contents = dir.readAll(desc.name, {.allowDeferredMissing = bound, .size = desc.size});
  if (!contents) throw std::runtime_error("Missing schema file: " + std::string(desc.name));
  auto size = contents->size();
  if (size != desc.size || size < 16)
    throw std::runtime_error("Invalid schema file: " + std::string(desc.name));
  auto body = std::span<const char>(*contents);
  if (XXH3_64bits(body.data(), body.size()) != desc.xxh3)
    throw std::runtime_error("Invalid schema file: " + std::string(desc.name));
  InputStream input(body.data(), body.data() + body.size());
  auto length = size - 16;
  input.seek(length);
  if ((uint64_t)input.readLong() != length || (uint64_t)input.readLong() != XXH3_64bits(body.data(), length))
    throw std::runtime_error("Invalid schema footer: " + std::string(desc.name));
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaInfo stored;
  if (!api::decode(stored, api::copyToPaddedInput(std::as_bytes(body.first(length)), arena), arena))
    throw std::runtime_error("Invalid stored schema");
  auto schema = Schema::fromStored(stored, std::move(binding));
  schema->file = {std::string(desc.name), desc.size, desc.xxh3};
  return remember(location, std::move(schema));
}

std::shared_ptr<Schema> SchemaCache::publish(Directory& dir, std::string_view incarnation, std::shared_ptr<Schema> schema) {
  std::pmr::monotonic_buffer_resource arena;
  std::vector<std::byte> bytes;
  if (!api::encode(schema->storedInfo(arena), bytes)) throw std::runtime_error("Cannot encode schema");
  auto contents = Manifest::withFooter(bytes);
  auto name = SchemaBinding::fileName(schema->binding.version);
  if (!dir.publishFile(name, contents, Directory::PublishMode::CREATE_ONLY)) {
    auto existing = dir.readAll(name);
    if (!existing || existing->size() != contents.size() || memcmp(existing->data(), contents.data(), contents.size()))
      throw std::runtime_error("Schema version already contains different bytes");
    std::array<std::string, 1> names{name};
    dir.sync(names);
  }
  schema->file = {name, contents.size(), XXH3_64bits(contents.data(), contents.size())};
  auto location = key(incarnation, schema->binding);
  return remember(location, std::move(schema));
}

}
