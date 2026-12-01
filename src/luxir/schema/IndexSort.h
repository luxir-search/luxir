// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace luxir {

// One key of an index sort: a physical column field and how it orders docs.
struct IndexSortKey {
  enum class Order : uint8_t { ASC = 0, DESC = 1, HILBERT = 2 };

  std::string field;
  Order order = Order::ASC;
  bool missingFirst = false;

  bool operator==(const IndexSortKey&) const = default;
};

// A document order: keys compare in turn, first key most significant, and
// ties keep the order the docs were in. A schema carries the order merges
// write (SchemaDef.index_sort); a segment carries the order its docs are in
// (SegmentInfo.index_sort), which outlives later schema changes.
struct IndexSortSpec {
  static constexpr size_t MAX_KEYS = 4;

  std::vector<IndexSortKey> keys;

  bool empty() const { return keys.empty(); }
  bool operator==(const IndexSortSpec&) const = default;

  // Docs in this order are also in `prefix` order: its keys lead these.
  bool startsWith(const IndexSortSpec& prefix) const {
    if (prefix.keys.size() > keys.size()) return false;
    for (size_t i = 0; i < prefix.keys.size(); i++) {
      if (!(keys[i] == prefix.keys[i])) return false;
    }
    return true;
  }
};

// Null: no order.
using IndexSortPtr = std::shared_ptr<const IndexSortSpec>;

// Whether docs in `order` (null: none) are in `wanted` order.
inline bool satisfiesIndexSort(const IndexSortPtr& order, const IndexSortSpec& wanted) {
  return order && order->startsWith(wanted);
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

// SegmentInfo.index_sort keys (api::IndexSortKey) to a spec; null when empty.
template <class WireKeys>
IndexSortPtr indexSortFromManifest(const WireKeys& wire) {
  if (wire.empty()) return nullptr;
  auto spec = std::make_shared<IndexSortSpec>();
  for (const auto& key : wire) {
    spec->keys.push_back({std::string(key.field), (IndexSortKey::Order)key.order, key.missing_first});
  }
  return spec;
}

} // namespace luxir
