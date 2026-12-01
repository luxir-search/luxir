// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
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
  const std::vector<uint32_t>* ordRanks;
  int32_t next = IntColReader::ENDDOC;
  bool descending;
  bool hilbert;
  bool mistyped = false;

public:
  IndexSortKeyCursor(PostingsReader& postingsReader, const IndexSortKey& sortKey,
                     const std::vector<uint32_t>* ordRanks = nullptr)
      : ordRanks(ordRanks),
        descending(sortKey.order == IndexSortKey::Order::DESC),
        hilbert(sortKey.order == IndexSortKey::Order::HILBERT) {
    // A segment where the field was never set has no keys.
    const auto* info = postingsReader.fieldInfo(sortKey.field);
    if (info == nullptr || info->numValues == 0) return;
    if (!hilbert && info->type == FieldType::STRING) {
      if (info->ordColumn() && info->terms()) ords.emplace(postingsReader, *info);
      else mistyped = true;
      return;
    }
    bool typed = hilbert ? info->type == FieldType::GEO_POINT : FieldType::isNumericColumn(info->type);
    if (!typed || (info->flags & FieldType::COLUMN_STORED) == 0) {
      mistyped = true;
      return;
    }
    reader.emplace(postingsReader, *info);
    docs.emplace(*reader);
    next = docs->next();
  }
  // The iterator points into this object's reader.
  IndexSortKeyCursor(const IndexSortKeyCursor&) = delete;
  IndexSortKeyCursor& operator=(const IndexSortKeyCursor&) = delete;

  // The segment holds the field under a type the key does not read (an older
  // schema generation typed it differently): its docs have no keys, so their
  // order says nothing about the column a later segment stores.
  bool exact() const { return !mistyped; }

  // Whether every doc has exactly one value, so the column's value at a doc
  // is its key.
  bool singleValued() const { return ords ? !ords->multiValued() : reader && !reader->multiValued(); }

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
    uint32_t ord;
    if (!ords->multiValued()) {
      ord = (uint32_t)ords->ordAt(doc);
    } else {
      const auto& with = ords->docsReader();
      int32_t rank = with.allRows() ? doc : with.rankOf(doc);
      if (rank < 0) return std::nullopt;
      auto [start, end] = ords->getStartEndValueRank(rank);
      OrdColReader::PointOrds values(*ords);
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

// Whether a segment's root docs already are in `spec` order: the order a
// merge would write them in, so no doc would move.
inline bool segmentInIndexSortOrder(PostingsReader& postingsReader, const IndexSortSpec& spec) {
  std::deque<IndexSortKeyCursor> cursors;
  for (const auto& sortKey : spec.keys) {
    cursors.emplace_back(postingsReader, sortKey);
    if (!cursors.back().exact()) return false;
  }
  // Per key: 0 or 2 places a doc without a value before or after the valued
  // docs (1), then the key breaks ties among those.
  struct Position {
    uint8_t group = 0;
    uint64_t key = 0;
    bool operator==(const Position&) const = default;
    auto operator<=>(const Position&) const = default;
  };
  std::vector<Position> previous(spec.keys.size()), current(spec.keys.size());
  int32_t maxDoc = postingsReader.maxDoc();
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    for (size_t k = 0; k < spec.keys.size(); k++) {
      auto key = cursors[k].key(doc);
      current[k] = key ? Position{1, *key} : Position{(uint8_t)(spec.keys[k].missingFirst ? 0 : 2), 0};
    }
    if (doc > 0 && current < previous) return false;
    previous.swap(current);
  }
  return true;
}

} // namespace luxir
