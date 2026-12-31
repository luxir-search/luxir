// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "luxir/util/StrRef.h"

namespace luxir {

// Suggests the same id for a stored field to every new segment, so that merges
// can copy compressed chunks, whose documents name their fields by id. Each
// segment records its own table, so a suggestion only affects merge cost.
class StoredFieldIds {
  using Ids = boost::unordered_flat_map<std::string, uint32_t, PackedTermHash, PackedTermEqual>;
  std::mutex mutex;
  Ids ids;
  uint32_t next = 0;
  int64_t followedBytes = 0;

public:
  // Bounds the unused ids a segment's table can list. Names past the limit
  // are numbered by each segment.
  static constexpr uint32_t LIMIT = 1024;

  std::optional<uint32_t> idOf(std::string_view name) {
    std::lock_guard lock(mutex);
    if (auto it = ids.find(name); it != ids.end()) return it->second;
    if (next == LIMIT) return {};
    ids.emplace(std::string(name), next);
    return next++;
  }

  // Merges into a segment of this many bytes keep its table. If it disagrees,
  // as it can after a restart, number later segments its way. Only a larger
  // segment can change that again.
  void follow(std::span<const PackedTerm> table, int64_t bytes) {
    std::lock_guard lock(mutex);
    if (bytes <= followedBytes) return;
    Ids followed;
    std::vector<bool> taken(std::min(table.size(), (size_t)LIMIT));
    boost::unordered_flat_set<std::string_view> pastLimit;
    for (size_t i = 0; i < table.size(); ++i) {
      if (table[i].empty()) continue;
      auto name = std::string_view(table[i]);
      if (i >= LIMIT) {
        pastLimit.insert(name);
      } else {
        followed.emplace(std::string(name), (uint32_t)i);
        taken[i] = true;
      }
    }
    // Other names keep their ids where they can. A table past the limit has
    // used up the ids, so its own names there get none.
    auto last = std::max(next, (uint32_t)taken.size());
    for (const auto& [name, id] : ids) {
      if (followed.contains(name) || pastLimit.contains(name)) continue;
      if (id >= taken.size() || !taken[id]) followed.emplace(name, id);
      else if (last < LIMIT) followed.emplace(name, last++);
    }
    ids.swap(followed);
    next = last;
    followedBytes = bytes;
  }
};

} // namespace luxir
