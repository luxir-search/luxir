// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "FieldBytes.h"

#include "FieldRecordCodec.h"
#include "PostingsReader.h"
#include "SegmentCore.h"

namespace luxir {

namespace {

void addField(const DecodedFieldRecord& info, int32_t maxDoc, FieldBytes& out) {
  using Kind = FieldBytes::Kind;
  auto add = [&](Kind kind, field_parts::Slice slice) { out.bytes[kind] += slice.bytes; };

  if (const auto* terms = info.terms()) {
    add(Kind::TERMS, terms->dictionaryBlocks());
    add(Kind::TERM_INDEX, info.termBlockOffsets());
    auto trie = info.termTrie();
    add(Kind::TERM_INDEX, trie);
    add(Kind::TERM_INDEX, terms->guide(trie));
    for (const auto& run : terms->runs) {
      add(Kind::POSTINGS, run.docs);
      add(Kind::POSITIONS, run.positions);
    }
  }
  if (const auto* grams = info.commonGrams()) {
    out.commonGramWords = grams->numWords;
    out.commonGramPairs = out.terms;
  }
  add(Kind::TERM_INDEX, info.idFilter());
  add(Kind::TERM_INDEX, info.frequentTerms());
  const auto* ends = info.valueEnds();
  if (const auto* column = ends ? &ends->number : info.numberColumn()) {
    add(Kind::COLUMN, column->blocks());
    add(Kind::COLUMN, column->index());
  }
  if (const auto* column = info.ordColumn()) {
    add(Kind::COLUMN, column->values());
    add(Kind::COLUMN, info.ordBlockMetadata(maxDoc));
  }
  if (const auto* column = info.bytesColumn()) {
    add(info.type == FieldType::VECTOR ? Kind::VECTORS : Kind::COLUMN, column->values);
    add(Kind::COLUMN_INDEX, column->endOffsets);
    add(Kind::COLUMN, column->ordValues());
    add(Kind::COLUMN, info.ordBlockMetadata(maxDoc));
  }
  if (const auto* points = info.points()) {
    add(Kind::POINTS, points->leaves());
    add(Kind::POINTS, info.pointsDirectory());
  }
  if (info.norms()) add(Kind::NORMS, info.normsValues(maxDoc));
  if (const auto* stored = info.stored()) {
    for (auto slice : {stored->chunks(), stored->dictionary(), stored->names(),
                       stored->firstDocs, stored->chunkOffsets}) {
      add(Kind::STORED, slice);
    }
  }
  if (!info.commonGrams()) add(Kind::DOCS_WITH_FIELD, info.docsBitmap());  // A pair field shares its parent's.
  add(Kind::COLUMN_INDEX, info.endValueRanks());
  add(Kind::COLUMN_INDEX, info.owners());
}

} // namespace

SegmentFieldBytes segmentFieldBytes(SegmentCore& core) {
  SegmentFieldBytes out;
  uint64_t attributed = 0;
  for (size_t space = 0; space < core.spaces().size(); space++) {
    auto* reader = core.spaceReader((SpaceOrdinal)space);
    for (int32_t ordinal = 0; ordinal < reader->numFields(); ordinal++) {
      auto info = reader->decodeField(ordinal);
      auto& entry = out.fields.emplace_back();
      entry.field = std::string((std::string_view)info->name);
      entry.type = info->type;
      entry.docs = (uint64_t)info->docsWithField;
      entry.values = (uint64_t)info->numValues;
      if (info->flags & FieldType::INDEX_DOCS) {
        const auto& totals = info->indexedTotals();
        entry.terms = (uint64_t)totals.numTerms;
        entry.postings = (uint64_t)totals.sumDocFreq;
        if (FieldType::hasPositions(info->flags)) entry.positions = (uint64_t)totals.sumTotalTermFreq;
      }
      addField(*info, reader->maxDoc(), entry);
      attributed += entry.total();
    }
  }
  uint64_t size = core.sizeInBytes();
  out.unattributed = size > attributed ? size - attributed : 0;
  return out;
}

} // namespace luxir
