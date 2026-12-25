// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "MergeOrder.h"
#include "OrdCollector.h"
#include "PostingsWriter.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/PosEnum.h"

namespace luxir {

struct PostingSource {
  TermsEnum::PostingsState state;
  const MergeOrder::Source* placement;
  int sourceOrd;
};

struct MergePostingStats {
  const Directory* directory = nullptr;
  bool extents = false;
  int64_t visits = 0, gathered = 0;
  uint64_t descriptorBytes = 0, payloadBytes = 0;
  size_t ranges = 0;
};

inline void visitPositionDeltas(PosEnum& positions, auto accept) {
  positions.startPositions();
  for (;;) {
    auto deltas = positions.nextPositionDeltaSpan();
    if (deltas.empty()) break;
    accept(deltas);
  }
}

template<DocsEnumTier Tier>
inline void writeMergedPosting(TextWriter& writer, int32_t doc, int32_t tf,
                               OrdCollector* ords, uint32_t ord, auto visit) {
  if (ords) ords->add(doc, ord);
  if constexpr (Tier == DocsEnumTier::POSITIONS) {
    writer.startDoc(doc);
    visit([&](std::span<const int32_t> deltas) { writer.appendPositionDeltas(deltas); });
    writer.endDoc(doc, tf);
  } else {
    writer.addDoc(doc, tf);
  }
}

// Each external posting consumes at least two occurrences beyond its first.
inline int64_t externalPositionBound(int64_t df, int64_t tf) {
  int64_t extra = tf - df;
  return extra + std::min(df, extra / 2);
}

// Upper bound for one term, including the source heads. A RAM-only term
// keeps its descriptors and positions resident in the field reservation.
int64_t postingWorkspaceBytes(int flags, size_t orderedHeads, int64_t docs, int64_t positionDeltas,
                              size_t batchBytes, bool resident);

template<DocsEnumTier Tier>
MergePostingStats mergePostingStreams(TextWriter& writer, std::span<const PostingSource> sources,
    OrdCollector* ords, uint32_t ord, const std::filesystem::path& privateTemps,
    int64_t workspace, size_t runBytes);

} // namespace luxir
