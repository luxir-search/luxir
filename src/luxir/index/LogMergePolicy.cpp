// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/index/LogMergePolicy.h"

#include <algorithm>
#include <functional>
#include <utility>

namespace luxir {

std::vector<MergeSpec> LogMergePolicy::findMerges(std::span<const MergeSegment> segments) const {
  struct Level {
    int32_t count = 0;
    uint64_t liveBytes = 0;
    int64_t liveDocs = 0;
  };
  std::vector<int32_t> levels;
  levels.reserve(segments.size());
  std::vector<Level> totals;
  for (const auto& segment : segments) {
    if (segment.terminal || segment.liveDocs == 0) {
      levels.push_back(-1);
      continue;
    }
    int32_t level = levelForRows(segment.liveRows());
    levels.push_back(level);
    if ((size_t)level >= totals.size()) totals.resize((size_t)level + 1);
    auto& total = totals[(size_t)level];
    total.count++;
    total.liveBytes += segment.liveBytes();
    total.liveDocs += segment.liveDocs;
  }
  std::vector<MergeSpec> merges;
  for (size_t level = 0; level < totals.size(); level++) {
    const auto& total = totals[level];
    if (total.count < 2) continue;
    if (total.count < mergeFactor && !limits.filled(total.liveBytes, total.liveDocs)) continue;
    auto& spec = merges.emplace_back();
    spec.reserve((size_t)total.count);
    for (size_t i = 0; i < segments.size(); i++) {
      if (levels[i] == (int32_t)level) spec.push_back(segments[i].segId);
    }
  }
  return merges;
}

std::vector<MergeSpec> LogMergePolicy::findIdleMerges(std::span<const MergeSegment> segments, bool settled) const {
  const int64_t growth = settled ? SETTLED_GROWTH : IDLE_GROWTH;
  std::vector<MergeSpec> merges;
  std::vector<std::pair<int64_t, uint64_t>> bin;  // live rows, segId
  uint64_t liveBytes = 0;
  int64_t liveDocs = 0;
  auto close = [&] {
    // Without a minimum growth, every small flush that goes quiet would
    // rewrite the segment the earlier idle merges built, up to half a cap
    // each time. Sources too large for the rest of their bin are left out,
    // largest first.
    std::ranges::sort(bin, std::greater{});
    int64_t rows = 0;
    for (const auto& member : bin) rows += member.first;
    size_t first = 0;
    while (bin.size() - first >= 2 && growth * bin[first].first > rows) rows -= bin[first++].first;
    if (bin.size() - first >= 2) {
      auto& spec = merges.emplace_back();
      spec.reserve(bin.size() - first);
      for (size_t i = first; i < bin.size(); i++) spec.push_back(bin[i].second);
      std::ranges::sort(spec);
    }
    bin.clear();
    liveBytes = 0;
    liveDocs = 0;
  };
  for (const auto& segment : segments) {
    if (segment.terminal || segment.liveDocs == 0) continue;
    uint64_t bytes = segment.liveBytes();
    if (!bin.empty() && !limits.fits(liveBytes + bytes, liveDocs + segment.liveDocs)) close();
    bin.emplace_back(segment.liveRows(), segment.segId);
    liveBytes += bytes;
    liveDocs += segment.liveDocs;
  }
  close();
  return merges;
}

}  // namespace luxir
