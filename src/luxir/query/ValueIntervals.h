// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/analysis/Analyzer.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/search/IndexReader.h"

namespace luxir {

template<auto OnReadEnd = nullptr, auto OnSkipZone = nullptr, auto Poll = nullptr>
class ValueIntervals {
public:
  struct Match {
    bool hit;
    int32_t nextPosition = 0;
  };

private:
  ColumnRange window;
  std::optional<IntColReader> column;
  std::optional<IntColReader::BlockValues> values;
  std::optional<screaming::BitSet::Iterator> docs;
  MonoReader* ranks = nullptr;
  int32_t zoneUpTo = -1;
  int32_t width;
  bool denseBounded = false;

  int32_t endAt(int64_t rank) {
    if constexpr (OnReadEnd != nullptr) OnReadEnd();
    return (int32_t) values->valueAt(rank);
  }

public:
  ValueIntervals(IndexReader::Segment& segment, const DecodedFieldRecord& field, bool needsEnds,
                 int32_t width, int64_t candidates)
      : width(width) {
    if (!needsEnds) return;
    column.emplace(segment.postingsReader(), field, *field.valueEnds(), &window);
    ranks = column->getEndValueRankReader();
    denseBounded = width >= 0 && column->leafBounded();
    // Decode batches for dense short-phrase walks. Sparse row ranks use
    // point selection, with the same window for both access patterns.
    values.emplace(*column, candidates < field.docsWithField / 16);
    if (!column->docsReader().allRows()) docs.emplace(column->docsReader().bitmapIterator());
  }

  int32_t nextCandidate(int32_t doc) {
    if (!denseBounded || doc <= zoneUpTo) return doc;
    constexpr auto leafSize = NumColumnFormat::LEAF_ZONE_SIZE;
    auto zones = column->leafMeta();
    for (int64_t leaf = doc / leafSize; leaf < zones.numLeafZones(); ++leaf) {
      auto zone = zones.leafZone(leaf);
      if (zone.min <= width && width <= zone.max) {
        zoneUpTo = (int32_t)(std::min<int64_t>(column->numValues(), (leaf + 1) * leafSize) - 1);
        return (int32_t)std::max<int64_t>(doc, leaf * leafSize);
      }
      if constexpr (OnSkipZone != nullptr) OnSkipZone();
    }
    return PostingsReader::END;
  }

  // Dense single values have no value-rank lookup. Positions and token
  // counts may disagree because analysis can produce stacks and holes.
  bool singleEnds(std::span<const int32_t> rows, std::span<int32_t> ends) {
    if (!column || !column->leafBounded()) return false;
    assert(rows.size() == ends.size());
    std::ranges::transform(rows, ends.begin(), [&](int32_t doc) { return endAt(doc); });
    return true;
  }

  bool mayHaveSingleEnd(int32_t from, int32_t past, int64_t lo, int64_t hi) const {
    if (!column || !column->leafBounded()) return true;
    constexpr int32_t size = NumColumnFormat::LEAF_ZONE_SIZE;
    for (int64_t leaf = from / size, last = (past - 1) / size; leaf <= last; ++leaf) {
      auto zone = column->leafMeta().leafZone(leaf);
      if (zone.min <= hi && zone.max >= lo) return true;
    }
    return false;
  }

  // The two adjacent widths correspond to alignment at the value start
  // and after an eligible lead. A rank-addressed or multi-value column
  // cannot answer this using docids.
  uint64_t keepSingleEnds(int32_t first, uint64_t candidates, int64_t lo, int64_t hi) {
    if (!column || !column->leafBounded()) return candidates;
    constexpr int32_t size = NumColumnFormat::LEAF_ZONE_SIZE;
    uint64_t kept = 0;
    while (candidates) {
      int32_t bit = std::countr_zero(candidates);
      int32_t doc = first + bit;
      int64_t leaf = doc / size;
      int32_t count = std::min(64, size - doc % size);
      uint64_t here = candidates & (~0ull >> (64 - count) << bit);
      candidates &= ~here;
      auto zone = column->leafMeta().leafZone(leaf);
      if (zone.min > hi || zone.max < lo) continue;
      if (lo <= zone.min && zone.max <= hi) {
        kept |= here;
        continue;
      }
      for (; here; here &= here - 1) {
        bit = std::countr_zero(here);
        auto end = endAt(first + bit);
        if (lo <= end && end <= hi) kept |= 1ull << bit;
      }
    }
    return kept;
  }

  // Visits the actual value intervals. The width test is exact even if the
  // analysis emitted stacks, stop-word holes, or trailing holes.
  bool visit(int32_t doc, auto&& test) {
    if (!column) return test(0, PostingsReader::END, true).hit;
    int32_t rank = doc;
    if (docs) {
      if (docs->val() < doc) docs->advance(doc);
      if (docs->val() != doc) return false;
      rank = docs->rank();
    }
    auto [first, past] = ranks ? ranks->valuesAt(rank) : std::pair<int64_t, int64_t>{rank, (int64_t)rank + 1};
    if (first < 0 || past <= first || past > column->numValues()) {
      throw SegmentCorruptError("invalid value-end ranks for phrase");
    }
    int64_t start = 0;
    auto rankOfEnd = first;
    size_t visited = 0;
    while (rankOfEnd < past) {
      if constexpr (Poll != nullptr) if ((visited++ & 255) == 0) Poll();
      auto end = endAt(rankOfEnd++);
      Match match{};
      if (start <= end && (width < 0 || end - start == width)) {
        match = test((int32_t)start, end, past - first == 1);
        if (match.hit) return true;
      }
      if (match.nextPosition == PostingsReader::END) break;
      start = (int64_t)end + TextPosition::GAP;
      // A later interval needs at least one position of every required word.
      if (past - rankOfEnd > 8 && match.nextPosition >= start) {
        auto next = screaming::gallopLowerBound(rankOfEnd, past, (int64_t)match.nextPosition + 1,
                                                [&](int64_t rank) { return endAt(rank); });
        if (next == past) break;
        if (next > rankOfEnd) start = (int64_t)endAt(next - 1) + TextPosition::GAP;
        rankOfEnd = next;
      }
    }
    return false;
  }
};

} // namespace luxir
