// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/ops/NumericReadAhead.h"

#include <algorithm>

#include "luxir/query/BKDQueryWeight.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/reader/SharedPartRound.h"
#include "luxir/search/SearchRequest.h"

namespace luxir {

NumericReadAhead::NumericReadAhead(SearchRequest& req, IndexReader& reader)
    : reader(reader),
      enabled(reader.hasCachedBaseImages() && !req.hasReadPinLimit() && currentReadScope() != nullptr) {}

void NumericReadAhead::column(size_t segment, const DecodedFieldRecord* info) {
  if (!enabled || !info || !info->numberColumn()) return;
  Column column{segment, info};
  if (std::ranges::find(columns, column) == columns.end()) columns.push_back(column);
}

void NumericReadAhead::pointsBetween(size_t segment, const DecodedFieldRecord& info, Edges edges) {
  if (enabled && info.points()) cuts.push_back({{segment, &info}, std::move(edges)});
}

// The directories are held, so which leaves the edges cut is known.
void NumericReadAhead::readCutLeaves(ReadScope& scope) {
  SharedPartRound round(scope);
  for (const auto& [column, edges] : cuts) {
    auto& postings = reader.segments()[column.segment].postingsReader();
    auto& core = postings.core();
    ColumnRange window;
    auto* input = PointsReader::windowIfCached(postings, *column.info, window);
    if (!input) continue;
    PointsReader points(postings, *column.info, input);
    auto leaves = column.info->points()->leaves();
    uint64_t gap = leafGapBytes(core, leaves);
    leaves.bytes += LinearPack::TAIL_PAD;
    std::vector<std::pair<uint64_t, uint64_t>> runs; // start, end
    auto addRun = [&](uint64_t start, uint64_t end) {
      if (!runs.empty() && start <= runs.back().second + gap) runs.back().second = std::max(runs.back().second, end);
      else runs.emplace_back(start, end);
    };
    PointsReader::CutLeaves cut(points);
    int64_t seen = 0;
    edges([&](int64_t edge) {
      if (auto leaf = cut.next(edge)) {
        auto [start, bytes] = points.windowExtent(*leaf);
        addRun(start, start + bytes);
      }
      if (++seen < MAX_EDGES) return true;
      if (!runs.empty()) addRun(runs.back().second, leaves.bytes);
      return false;
    });
    for (auto [start, end] : runs) round.add(core, leaves.subSlice(start, end - start), PartKind::POINTS);
  }
  round.finish();
}

void NumericReadAhead::read() {
  auto* scope = currentReadScope();
  if (!enabled || !scope || (columns.empty() && cuts.empty())) return;
  try {
    SharedPartRound round(*scope);
    for (const auto& cut : cuts) {
      round.add(reader.segments()[cut.column.segment].postingsReader().core(), cut.column.info->pointsDirectory(),
                PartKind::POINTS_INDEX);
    }
    for (auto [ord, info] : columns) {
      auto& segment = reader.segments()[ord];
      auto& core = segment.postingsReader().core();
      const auto* column = info->numberColumn();
      if (info->docsWithField != segment.maxDoc()) round.add(core, info->docsBitmap(), PartKind::DOCS_BITMAP);
      round.add(core, column->blocks(), PartKind::COLUMN);
      round.add(core, column->index(), PartKind::COLUMN_INDEX);
      if (auto ranks = info->endValueRanks()) round.add(core, ranks, PartKind::COLUMN_INDEX);
    }
    round.finish();
    if (!cuts.empty()) readCutLeaves(*scope);
  } catch (const RequestInterrupted&) {
    throw;
  } catch (...) {
  }
}

} // namespace luxir
