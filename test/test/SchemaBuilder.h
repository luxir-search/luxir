// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Arena-backed builder for api::SchemaDef test fixtures: name-keyed fields and
// templates matching the proto's map shape.  Returned FieldDef references are
// stable (deque-backed), so callers set properties directly:
//
//   SchemaBuilder b;
//   auto& f = b.field("price");
//   f.type = api::FieldDef::FieldClass::INT;
//   f.index = api::FieldDef::IndexMode::RANGE;
//   b.set(helper.collection());

#include <deque>
#include <memory_resource>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "luxir/api/build.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/schema/Schema.h"
#include "luxir/server/LuxirNode.h"

namespace luxir {

namespace test {

inline api::VectorAnnDef pqAnn(int32_t nlist = 0, int32_t m = 0, int32_t bits = 8) {
  api::VectorAnnDef ann;
  ann.codec = api::VectorAnnDef::Codec::PQ;
  ann.nlist = nlist;
  auto& pq = ann.pq.emplace();
  pq.m = m;
  pq.bits = bits;
  return ann;
}

inline api::VectorAnnDef rabitqAnn(int32_t nlist = 0, int32_t bits = 1, int32_t queryBits = 4) {
  api::VectorAnnDef ann;
  ann.codec = api::VectorAnnDef::Codec::RABITQ;
  ann.nlist = nlist;
  auto& rabitq = ann.rabitq.emplace();
  rabitq.bits = bits;
  rabitq.query_bits = queryBits;
  return ann;
}

} // namespace test

class SchemaBuilder {
  using Pair = std::pair<std::string_view, hpp_proto::indirect_view<api::FieldDef>>;
  std::pmr::monotonic_buffer_resource arena_;
  std::deque<Pair> fields_;
  std::deque<Pair> templates_;
  std::vector<Pair> fieldsFlat_;
  std::vector<Pair> templatesFlat_;
  std::optional<api::SchemaDef::IndexSort> indexSortSetting;
  std::vector<api::SchemaDef::IndexSort::Key> indexSortKeys;
  std::vector<std::pair<std::string_view, api::StoredResourceDef>> resources_;
  std::optional<api::SchemaDef::IdMode> idMode_;

  api::FieldDef& add(std::deque<Pair>& out, std::string_view name) {
    auto* def = api::build::allocMessage<api::FieldDef>(arena_);
    out.push_back({api::build::arenaStr(arena_, name), def});
    return *def;
  }

public:
  std::pmr::memory_resource& mr() { return arena_; }

  // Add a concrete field / a template (abstract suffix or parent) definition.
  api::FieldDef& field(std::string_view name) { return add(fields_, name); }
  api::FieldDef& templ(std::string_view name) { return add(templates_, name); }

  SchemaBuilder& idMode(api::SchemaDef::IdMode mode) { idMode_ = mode; return *this; }

  // Add a stored_resources entry; the reference is valid until the next call.
  api::StoredResourceDef& storedResource(std::string_view name) {
    return resources_.emplace_back(api::build::arenaStr(arena_, name), api::StoredResourceDef{}).second;
  }

  api::FieldDef& variant(api::FieldDef& field, std::string_view label) {
    auto* def = api::build::allocMessage<api::FieldDef>(arena_);
    if (!field.variants) field.variants.emplace();
    auto previous = field.variants->entries;
    auto* entries = api::build::allocArray(field.variants->entries, previous.size() + 1, arena_);
    if (!previous.empty()) std::copy(previous.begin(), previous.end(), entries);
    entries[previous.size()] = {api::build::arenaStr(arena_, label), def};
    return *def;
  }

  api::FieldDef& normalizer(api::FieldDef& field, std::initializer_list<std::string_view> filters) {
    auto& def = field.normalizer.emplace();
    auto* out = api::build::allocArray(def.filters, filters.size(), arena_);
    size_t i = 0;
    for (auto filter : filters) out[i++].name = api::build::arenaStr(arena_, filter);
    return field;
  }

  // Convenience: set an analyzer of parameterless components on a (text)
  // field def.  nullopt leaves the tokenizer component absent.
  api::FieldDef& analyzer(api::FieldDef& f, std::optional<std::string_view> tokenizer,
                          std::initializer_list<std::string_view> filters = {}) {
    auto& a = f.analyzer.emplace();
    if (tokenizer) a.tokenizer.emplace().name = api::build::arenaStr(arena_, *tokenizer);
    auto* fl = api::build::allocArray(a.filters, filters.size(), arena_);
    std::size_t i = 0;
    for (auto filter : filters) fl[i++].name = api::build::arenaStr(arena_, filter);
    return f;
  }

  // Add a SchemaDef.index_sort key.
  void indexSort(std::string_view field,
                 api::SchemaDef::IndexSort::Order order = api::SchemaDef::IndexSort::Order::ASC) {
    indexSortKeys.push_back({api::build::arenaStr(arena_, field), order, api::SchemaDef::IndexSort::Missing::LAST});
    indexSortSetting.emplace();
  }

  // The built def views this builder's storage; keep the builder alive while using it.
  api::SchemaDef def() {
    fieldsFlat_.assign(fields_.begin(), fields_.end());
    templatesFlat_.assign(templates_.begin(), templates_.end());
    api::SchemaDef d;
    d.fields = api::map_view<std::string_view, hpp_proto::indirect_view<api::FieldDef>>(
      std::span<const Pair>(fieldsFlat_.data(), fieldsFlat_.size()));
    d.templates = api::map_view<std::string_view, hpp_proto::indirect_view<api::FieldDef>>(
      std::span<const Pair>(templatesFlat_.data(), templatesFlat_.size()));
    d.index_sort = indexSortSetting;
    if (d.index_sort) d.index_sort->keys = indexSortKeys;
    d.stored_resources = api::map_view<std::string_view, api::StoredResourceDef>(
      std::span<const std::pair<std::string_view, api::StoredResourceDef>>(resources_.data(), resources_.size()));
    d.id_mode = idMode_;
    return d;
  }

  std::shared_ptr<Schema> build(const Schema* base = nullptr) {
    return Schema::fromProto(def(), base);
  }

  // Apply through the collection's schema transaction.
  std::shared_ptr<Schema> set(Collection& c) {
    return c.updateSchema(def(), api::SchemaRequest_::Mode::SET)->schema;
  }
  std::shared_ptr<Schema> replaceAll(Collection& c) {
    return c.updateSchema(def(), api::SchemaRequest_::Mode::REPLACE_ALL)->schema;
  }
};

} // namespace luxir
