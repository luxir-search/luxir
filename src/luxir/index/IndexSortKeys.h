// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

#include "luxir/reader/IntColReader.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/schema/FieldType.h"
#include "luxir/schema/IndexSort.h"
#include "luxir/util/geo.h"

namespace luxir {

enum class IndexKeyBinding { ABSENT, READABLE, UNAVAILABLE };

inline IndexKeyBinding bindIndexKey(const DecodedFieldRecord* info, const IndexSortKey& key) {
  if (!info || !info->docsWithField) return IndexKeyBinding::ABSENT;
  if (info->type != key.type || info->typeParameters != key.typeParameters ||
      !(info->flags & FieldType::COLUMN_STORED)) return IndexKeyBinding::UNAVAILABLE;
  bool readable = key.usesOrdinals() ? info->ordColumn() && info->terms() : info->numberColumn() != nullptr;
  return readable ? IndexKeyBinding::READABLE : IndexKeyBinding::UNAVAILABLE;
}

// One index sort key of a segment's root docs, read front to back. A key is
// the doc's value flipped to unsigned order (complemented when descending),
// or its Hilbert key, so every order compares keys ascending. A multi-valued
// doc keys by its minimum value ascending, its maximum descending and its
// minimum Hilbert key.
//
// A string field keys by its column ordinal, which follows term order within
// the segment. To compare docs of several segments, pass `ordRanks`: the
// place of each of this segment's ordinals among the terms of them all.
class IndexSortKeyCursor {
  std::optional<IntColReader> reader;
  std::optional<IntColReader::Iterator> docs;
  std::optional<OrdColReader> ords;
  std::optional<OrdColReader::Iterator> ordDocs;
  int32_t ordAdvances = 0;
  const std::vector<uint32_t>* ordRanks;
  int32_t next = IntColReader::ENDDOC;
  bool descending;
  bool hilbert;
  IndexKeyBinding binding;

public:
  IndexSortKeyCursor(PostingsReader& postingsReader, const IndexSortKey& sortKey,
                     const std::vector<uint32_t>* ordRanks = nullptr)
      : ordRanks(ordRanks),
        descending(sortKey.order == IndexSortKey::Order::DESC),
        hilbert(sortKey.order == IndexSortKey::Order::HILBERT) {
    const auto* info = postingsReader.fieldInfo(sortKey.field);
    binding = bindIndexKey(info, sortKey);
    if (binding != IndexKeyBinding::READABLE) return;
    if (sortKey.usesOrdinals()) {
      ords.emplace(postingsReader, *info);
      ordDocs.emplace(*ords);
      return;
    }
    reader.emplace(postingsReader, *info);
    docs.emplace(*reader);
    next = docs->next();
  }
  // The iterator points into this object's reader.
  IndexSortKeyCursor(const IndexSortKeyCursor&) = delete;
  IndexSortKeyCursor& operator=(const IndexSortKeyCursor&) = delete;

  int32_t ordinalAdvances() const { return ordAdvances; }
  IndexKeyBinding physicalBinding() const { return binding; }

  // The key of `doc`, or nothing when it has no value. Docs must be asked in
  // increasing order.
  std::optional<uint64_t> key(int32_t doc) {
    if (ords) return ordKey(doc);
    while (next < doc) next = docs->next();
    if (next != doc) return std::nullopt;
    uint64_t key;
    if (hilbert) {
      auto [start, end] = reader->multiValued() ? reader->getStartEndValueRank(docs->rank())
          : std::pair<int64_t, int64_t>(docs->rank(), docs->rank() + 1);
      key = UINT64_MAX;
      for (int64_t r = start; r < end; r++) key = std::min(key, geo::hilbertKey(docs->values().valueAt(r)));
    } else {
      int64_t value = reader->multiValued()
          ? reader->selectedValue(docs->rank(), descending, docs->values())
          : docs->value();
      key = (uint64_t)value ^ (1ULL << 63);
      if (descending) key = ~key;
    }
    return key;
  }

private:
  // Ordinal 0 is a doc without a value.
  std::optional<uint64_t> ordKey(int32_t doc) {
    while (ordDocs->docId() < doc) {
      ordDocs->next();
      ++ordAdvances;
    }
    if (ordDocs->docId() != doc) return std::nullopt;
    uint32_t ord;
    if (!ords->multiValued()) {
      ord = (uint32_t)ordDocs->value();
    } else {
      auto [start, end] = ords->getStartEndValueRank(ordDocs->rank());
      auto& values = ordDocs->values();
      ord = (uint32_t)values.valueAt(start);
      for (int64_t i = start + 1; i < end; i++) {
        uint32_t value = (uint32_t)values.valueAt(i);
        ord = descending ? std::max(ord, value) : std::min(ord, value);
      }
    }
    if (ord == 0) return std::nullopt;
    uint64_t key = ordRanks ? (*ordRanks)[ord] : ord;
    return descending ? ~key : key;
  }
};

// Scan finished physical rows. A descending adjacent pair cuts the prefix
// at its first unequal key; the remaining pairs can shorten it further.
inline size_t scanIndexSortPrefix(PostingsReader& postingsReader, std::span<const IndexSortKey> keys,
                                  std::optional<unsigned> expectedPopulated = {}) {
  std::deque<IndexSortKeyCursor> cursors;
  for (const auto& sortKey : keys) {
    cursors.emplace_back(postingsReader, sortKey);
    auto binding = cursors.back().physicalBinding();
    size_t k = cursors.size() - 1;
    if (binding == IndexKeyBinding::UNAVAILABLE ||
        (expectedPopulated && (binding == IndexKeyBinding::READABLE) != (bool)(*expectedPopulated & (1u << k)))) {
      cursors.pop_back();
      break;
    }
  }
  // Per key: 0 or 2 places a doc without a value before or after the valued
  // docs (1), then the key breaks ties among those.
  struct Position {
    uint8_t group = 0;
    uint64_t key = 0;
    bool operator==(const Position&) const = default;
    auto operator<=>(const Position&) const = default;
  };
  unsigned observedPopulated = 0;
  size_t prefix = cursors.size();
  std::array<Position, IndexSortSpec::MAX_KEYS> previous, current;
  int32_t maxDoc = postingsReader.maxDoc();
  for (int32_t doc = 0; prefix && doc < maxDoc; doc++) {
    for (size_t k = 0; k < prefix; k++) {
      auto key = cursors[k].key(doc);
      if (key) observedPopulated |= 1u << k;
      current[k] = key ? Position{1, *key} : Position{(uint8_t)(keys[k].missingFirst ? 0 : 2), 0};
    }
    if (doc) {
      for (size_t k = 0; k < prefix; ++k) {
        if (current[k] == previous[k]) continue;
        if (current[k] < previous[k]) prefix = k;
        break;
      }
    }
    previous.swap(current);
  }
  for (size_t k = 0; k < prefix; ++k) {
    if ((bool)(observedPopulated & (1u << k)) != (cursors[k].physicalBinding() == IndexKeyBinding::READABLE)) return k;
  }
  return prefix;
}

} // namespace luxir
