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
// the segment. Across sources the selected ordinal names dictionary bytes.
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

  void rewind() {
    if (ords) ordDocs.emplace(*ords);
    if (docs) {
      docs->reset();
      next = docs->next();
    }
  }
  int32_t ordinalAdvances() const { return ordAdvances; }
  IndexKeyBinding physicalBinding() const { return binding; }

  // The key of `doc`, or nothing when it has no value. Docs must be asked in
  // increasing order.
  std::optional<uint64_t> key(int32_t doc) {
    if (ords) return ordKey(doc);
    while (next < doc) next = docs->next();
    if (next != doc) return std::nullopt;
    return numberAt(docs->rank());
  }

  // Isolated endpoint or a row in an arbitrary permutation. This lookup
  // leaves the sequential presence cursors in place.
  std::optional<uint64_t> pointKey(int32_t doc) {
    if (ords) {
      int32_t rank = ords->docsReader().rankOf(doc);
      return rank < 0 ? std::nullopt : ordinalAt(doc, rank);
    }
    if (!reader) return {};
    int32_t rank = reader->docsReader().rankOf(doc);
    return rank < 0 ? std::nullopt : numberAt(rank);
  }

private:
  std::optional<uint64_t> numberAt(int32_t rank) {
    auto& values = docs->values();
    if (hilbert) {
      auto [start, end] = reader->multiValued() ? reader->getStartEndValueRank(rank)
          : std::pair<int64_t, int64_t>(rank, rank + 1);
      uint64_t h = UINT64_MAX;
      for (int64_t i = start; i < end; ++i) h = std::min(h, geo::hilbertKey(values.valueAt(i)));
      return h;
    }
    int64_t value = reader->multiValued() ? reader->selectedValue(rank, descending, values) : values.valueAt(rank);
    uint64_t key = (uint64_t)value ^ (1ULL << 63);
    return descending ? ~key : key;
  }

  // Ordinal 0 is a doc without a value.
  std::optional<uint64_t> ordKey(int32_t doc) {
    while (ordDocs->docId() < doc) {
      ordDocs->next();
      ++ordAdvances;
    }
    if (ordDocs->docId() != doc) return std::nullopt;
    return ordinalAt(doc, ordDocs->rank());
  }

  std::optional<uint64_t> ordinalAt(int32_t doc, int32_t rank) {
    uint32_t ord;
    if (!ords->multiValued()) {
      ord = (uint32_t)ordDocs->values().valueAt(ords->docIdIndexed() ? doc : rank);
    } else {
      auto [start, end] = ords->getStartEndValueRank(rank);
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

struct IndexKeyPosition {
  uint8_t group = 0;
  uint64_t value = 0;
  auto operator<=>(const IndexKeyPosition&) const = default;

  static IndexKeyPosition of(std::optional<uint64_t> key, bool missingFirst) {
    return key ? IndexKeyPosition{1, *key} : IndexKeyPosition{(uint8_t)(missingFirst ? 0 : 2), 0};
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
  unsigned observedPopulated = 0;
  size_t prefix = cursors.size();
  std::array<IndexKeyPosition, IndexSortSpec::MAX_KEYS> previous, current;
  int32_t maxDoc = postingsReader.maxDoc();
  for (int32_t doc = 0; prefix && doc < maxDoc; doc++) {
    for (size_t k = 0; k < prefix; k++) {
      auto key = cursors[k].key(doc);
      if (key) observedPopulated |= 1u << k;
      current[k] = IndexKeyPosition::of(key, keys[k].missingFirst);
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
