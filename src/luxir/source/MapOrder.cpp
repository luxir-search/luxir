// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "MapOrder.h"

#include <algorithm>
#include <memory>
#include <new>
#include <utility>

#include "luxir/api/build.h"

namespace luxir::source {

namespace {

using IV = ::hpp_proto::indirect_view<api::Val>;
using Entry = std::pair<std::string_view, IV>;

// The sorted form of a value holding objects, or `val` itself when every
// object in it is already in order.
const api::Val* sortedVal(const api::Val& val, std::pmr::memory_resource& mr) {
  if (const auto* map = std::get_if<api::Map>(&val.kind)) {
    api::Map sorted = sortKeys(*map, mr);
    if (sorted.fields.data() == map->fields.data()) return &val;
    auto* out = api::build::allocMessage<api::Val>(mr);
    out->kind = sorted;
    return out;
  }
  if (const auto* arr = std::get_if<api::ArrVal>(&val.kind)) {
    api::Val* copy = nullptr;
    std::span<const api::Val> elements;
    for (size_t i = 0; i < arr->v.size(); i++) {
      const auto* element = sortedVal(arr->v[i], mr);
      if (element == &arr->v[i]) continue;
      if (!copy) {
        copy = api::build::allocArray(elements, arr->v.size(), mr);
        std::ranges::copy(arr->v, copy);
      }
      copy[i] = *element;
    }
    if (!copy) return &val;
    auto* out = api::build::allocMessage<api::Val>(mr);
    out->kind = api::ArrVal{elements};
    return out;
  }
  return &val;
}

}  // namespace

api::Map sortKeys(const api::Map& map, std::pmr::memory_resource& mr) {
  const auto& fields = map.fields;
  Entry* copy = nullptr;
  auto own = [&] {
    if (copy) return;
    copy = (Entry*)mr.allocate(sizeof(Entry) * fields.size(), alignof(Entry));
    std::uninitialized_copy(fields.begin(), fields.end(), copy);
  };
  for (size_t i = 0; i < fields.size(); i++) {
    const api::Val& val = *fields[i].second;
    const auto* sorted = sortedVal(val, mr);
    if (sorted == &val) continue;
    own();
    copy[i].second = IV(const_cast<api::Val*>(sorted));
  }
  if (!std::ranges::is_sorted(fields, {}, &Entry::first)) {
    own();
    std::ranges::stable_sort(copy, copy + fields.size(), {}, &Entry::first);
  }
  if (!copy) return map;
  api::Map out;
  out.fields = api::map_view<std::string_view, IV>(std::span<const Entry>(copy, fields.size()));
  return out;
}

}  // namespace luxir::source
