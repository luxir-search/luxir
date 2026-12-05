// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "EmitDocs.h"
#include "luxir/reader/NumericPoints.h"

namespace luxir {

bool loadCachedNumColForSegment(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& info,
                                std::span<RowIndex> rows, std::span<const segdoc> segDocs,
                                const RetrievalBatch::NumericWriter& writer, RetrievalBatch& retrieval) {
  auto& core = postings.core();
  if (!NumericPoints::supports(info) || !core.isCached(info.numberColumn()->blocks())) return false;
  retrieval.checkCancelled();
  if (req.hasReadPinLimit()) {
    retrieval.deferNumericRows(postings, info, rows, segDocs, writer);
    return true;
  }
  NumericPoints points(info, postings.maxDoc());
  ReadScopeAccess pins(req.readScope);
  std::optional<DocsReader> docs;
  if (!points.dense()) {
    auto range = core.part(points.bitmap, PartKind::DOCS_BITMAP).whole();
    auto view = pins.tryPin(range);
    if (!view) {
      retrieval.deferNumericRows(postings, info, rows, segDocs, writer);
      return true;
    }
    docs.emplace(*view, info.docsWithField, postings.maxDoc());
  }

  // A resident column is bound once with its directory: in headroom by one residency check,
  // while pins are recorded by one item record when values and directory fit the run's bound.
  auto payload = core.part(points.payload, PartKind::COLUMN).whole();
  auto directoryRange = core.part(points.directory, PartKind::COLUMN_INDEX).whole();
  std::optional<ReadScopeAccess::ItemRead> cover;
  const char* whole = nullptr;
  std::optional<ReadView> directory;
  if (!req.testForceNumericPoints) {
    auto& owner = pins.owner(payload.file());
    if (owner.headroom()) {
      auto parts = std::array{SegmentCore::TypedSlice{points.payload, PartKind::COLUMN},
                              SegmentCore::TypedSlice{points.directory, PartKind::COLUMN_INDEX}};
      std::array<ReadView, 2> views;
      if (core.tryAdjacentSlices(pins, parts, views)) {
        whole = views[0].data();
        directory = views[1];
      }
    } else if (owner.pinNodes()) {
      uint32_t chunkLimit = 2 * (uint32_t)std::min<size_t>(rows.size(), 64);
      cover.emplace(pins, payload, directoryRange, chunkLimit);
      if (auto views = *cover ? cover->tryBindAdjacent(payload, directoryRange) : std::nullopt) {
        observeOrdinalRead([&] { return payload; });
        whole = (*views)[0].data();
        directory = (*views)[1];
      } else {
        cover.reset();
      }
    }
  }
  if (!directory) {
    directory = pins.tryPin(directoryRange);
    if (!directory) {
      retrieval.deferNumericRows(postings, info, rows, segDocs, writer);
      return true;
    }
  }

  RetrievalBatch::NumericMisses misses;
  {
    NumericPoints::Cursor cursor(points, core, pins, *directory, whole);
    auto load = [&](auto&& rankOf) {
      for (auto row : rows) {
        int32_t rank = rankOf(segDocs[row].docId());
        if (rank < 0) continue;
        int64_t value;
        if (cursor.tryValue(rank, value)) [[likely]] {
          writer.write(row, value);
        } else {
          retrieval.deferNumericPoint(misses, postings, info, rank, row, cursor.block(), writer);
        }
      }
    };
    if (!docs) {
      load([](int32_t doc) { return doc; });
    } else {
      auto iter = docs->bitmapIterator();
      int32_t found = -1;
      load([&](int32_t doc) {
        if (found < doc) found = iter.advance(doc);
        return found == doc ? iter.rank() : -1;
      });
    }
  }
  cover.reset();
  if (misses) retrieval.finish(std::move(misses));
  return true;
}

} // namespace luxir
