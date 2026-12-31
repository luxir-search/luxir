// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/reader/FrequentTerms.h"

#include "luxir/reader/CatalogIO.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"

namespace luxir {

void forEachFrequentTerm(PostingsReader& reader, const DecodedFieldRecord& field,
                         std::function_ref<void(field_parts::FrequentTerm)> visit) {
  auto slice = field.frequentTerms();
  assert(slice);
  if (!slice.bytes) return;
  auto docs = (uint32_t)field.docsWithField;
  auto terms = (uint32_t)field.indexedTotals().numTerms;
  auto cutoff = (uint32_t)field_parts::frequentTermLocalCutoff(field.docsWithField);
  auto bytes = reader.core().slice(slice, PartKind::COLUMN);
  catalog_io::Reader input(bytes, {"frequent terms",
      segmentReadContext(reader.core(), field, slice.location.filenum())});
  uint32_t ordinal = 0;  // One-based while decoding deltas.
  uint32_t count = 0;
  while (!input.remaining().empty()) {
    if (!(count++ & 127) && currentReadFrame.caller) currentReadFrame.caller->check();
    if (cutoff == 1) {
      ++ordinal;
      auto df = input.readByte();
      if (!df || df > docs) input.invalid("invalid dense document frequency");
      visit({ordinal - 1, df});
    } else {
      auto delta = (uint32_t)input.readVarUInt(terms - ordinal);
      auto df = (uint32_t)input.readVarUInt(docs);
      if (!delta || df < cutoff) input.invalid("invalid ordinal or document frequency");
      ordinal += delta;
      visit({ordinal - 1, df});
    }
  }
}

} // namespace luxir
