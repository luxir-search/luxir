// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>

#include "luxir/codec/StringDictionary.h"
#include "luxir/index/IntColWriter.h"
#include "luxir/index/OrdColWriter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/FieldParts.h"

namespace luxir {

// Writes a finished dictionary as a bytes column: the sorted entries, their
// end offsets when their sizes differ, and the entry ordinal of every value
// rank, which `forEachOrd` hands its visitor in rank order, as an ord column
// of PREDICTED blocks (ordinals stored from 1). `plainBytes` is the size of
// the values as a plain column.
template <class ForEachOrd>
field_parts::BytesColumn writeStringDictionary(PostingsWriter& postingsWriter, MemPool& pool,
                                               const StringDictionary& dictionary, uint64_t plainBytes,
                                               ForEachOrd&& forEachOrd) {
  auto entries = dictionary.sortedEntries();
  assert(!entries.empty());
  field_parts::BytesColumn column;
  column.entries = entries.size();
  column.valueBytes = plainBytes;
  auto values = postingsWriter.getOutputStream();
  for (auto entry : entries) values->write(entry.data(), entry.size());
  column.values = postingsWriter.finishStream(std::move(values));

  auto size = entries.front().size();
  if (!std::ranges::all_of(entries, [size](std::string_view entry) { return entry.size() == size; })) {
    auto guard = pool.rewindScopeGuard();
    auto out = postingsWriter.getOutputStream();
    MonoWriter endOffsets(pool, *out);
    int64_t end = 0;
    for (auto entry : entries) endOffsets.addInt64(end += (int64_t)entry.size());
    column.endOffsets = endOffsets.finish(postingsWriter, std::move(out));
  }

  auto out = postingsWriter.getOutputStream();
  uint64_t start = out->size();
  PredictedOrdsWriter ords(*out);
  forEachOrd([&](uint32_t ord) { ords.add(ord + 1); });
  column.ords.valuesBytes = ords.finish();
  column.ords.mode = field_parts::OrdMode::PREDICTED;
  column.ords.indexing = field_parts::OrdIndexing::RANK;
  column.ords.location = postingsWriter.finishStream(std::move(out)).location.addOffset(start);
  return column;
}

} // namespace luxir
