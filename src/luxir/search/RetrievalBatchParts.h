// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared by the retrieval batch's two translation units. The dictionary cursor stays in a
// small unit of its own so its warm lookups keep their inlining; the shared rounds and the
// stored runs live in the other.

#include <stdexcept>

#include "luxir/reader/FieldParts.h"
#include "luxir/store/ReadScopeAccess.h"

namespace luxir::retrieval {

// A small table costs one bounded read and routes every requested block in that dictionary.
inline constexpr uint64_t WHOLE_OFFSETS_BYTES = 8192;
// A source that reads through a wider gap rather than pay a second request takes a table up to that
// width whole as well. The table needs no ordinal, so it joins the ordinals' wave, and the blocks
// follow in the next: no wave waits on an offset window.
inline bool wholeOffsets(const InputFile& file, field_parts::Slice offsets) {
  return offsets.bytes <= WHOLE_OFFSETS_BYTES || offsets.bytes <= file.readThroughBytes();
}
// Bound the combined block and offset bytes for an unlimited request's whole read.
inline constexpr uint64_t COLD_WHOLE_DICTIONARY_BYTES = 64 * 1024;

inline bool demandWholeDictionary(field_parts::Slice blocks, field_parts::Slice offsets) {
  return blocks.bytes + offsets.bytes <= COLD_WHOLE_DICTIONARY_BYTES;
}

inline ReadView checkedView(ReadView view, uint64_t bytes) {
  if (view.size() != bytes || (bytes && !view.data())) [[unlikely]] {
    throw std::out_of_range("term view does not match its extent");
  }
  return view;
}

} // namespace luxir::retrieval
