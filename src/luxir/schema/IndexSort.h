// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/schema/FieldType.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace luxir {

// One key of an index sort: a physical column field and how it orders docs.
struct IndexSortKey {
  enum class Order : uint8_t { ASC = 0, DESC = 1, HILBERT = 2 };

  std::string field;
  Order order = Order::ASC;
  bool missingFirst = false;
  FieldType::Type type = FieldType::NONE;
  uint32_t typeParameters = 0;

  bool usesOrdinals() const { return FieldType::storage(type) == FieldType::Storage::TERMS; }

  bool operator==(const IndexSortKey&) const = default;
};

// A document order: keys compare in turn, first key most significant, and
// ties keep the order the docs were in. A schema carries the order merges
// write (SchemaDef.index_sort); a segment carries the order its docs are in
// (SegmentInfo.index_sort), which outlives later schema changes.
struct IndexSortSpec {
  static constexpr size_t MAX_KEYS = 4;

  std::vector<IndexSortKey> keys;

  bool operator==(const IndexSortSpec&) const = default;

  // Docs in this order are also in `prefix` order: its keys lead these.
  bool startsWith(std::span<const IndexSortKey> prefix) const {
    if (prefix.size() > keys.size()) return false;
    for (size_t i = 0; i < prefix.size(); i++) {
      if (!(keys[i] == prefix[i])) return false;
    }
    return true;
  }
};

// Null: no order.
using IndexSortPtr = std::shared_ptr<const IndexSortSpec>;

inline IndexSortPtr indexSortPrefix(const IndexSortPtr& spec, size_t length) {
  if (!length) return {};
  if (length == spec->keys.size()) return spec;
  auto prefix = std::make_shared<IndexSortSpec>();
  prefix->keys.assign(spec->keys.begin(), spec->keys.begin() + length);
  return prefix;
}

// "ts:desc,loc:hilbert,n:missing_first"; empty for no order. For stats, logs
// and tests.
inline std::string describe(const IndexSortSpec* spec) {
  std::string out;
  if (spec == nullptr) return out;
  for (const auto& key : spec->keys) {
    if (!out.empty()) out += ',';
    out += key.field;
    if (key.order == IndexSortKey::Order::DESC) out += ":desc";
    if (key.order == IndexSortKey::Order::HILBERT) out += ":hilbert";
    if (key.missingFirst) out += ":missing_first";
  }
  return out;
}
inline std::string describe(const IndexSortPtr& spec) { return describe(spec.get()); }

namespace api { struct IndexSortKey; }

// The manifest describes an immutable physical order, independent of the
// current schema. An invalid clause disqualifies the whole certificate.
IndexSortPtr indexSortFromManifest(std::span<const api::IndexSortKey> wire, const IndexSortPtr& previous = {});

} // namespace luxir
