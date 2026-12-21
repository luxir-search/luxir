// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/SegmentCore.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <ranges>
#include <string_view>
#include <utility>

#include "DocsReader.h"
#include "ReaderErrors.h"
#include "IntColReader.h"
#include "PostingsReader.h"
#include "luxir/codec/LinearPack.h"
#include "luxir/codec/OrdColumnFormat.h"
#include "luxir/util/log.h"

namespace luxir {

// Reads a string or ID column as ordinals into the field's term dictionary.
class OrdColReader {
public:
  static constexpr uint32_t BLOCK_SIZE = OrdColumnFormat::BLOCK_SIZE;
  static constexpr uint32_t BULK_SIZE = OrdColumnFormat::BULK_SIZE;
  // The measured point-to-bulk cost ratio spans 5.5x to 10x, putting the raw
  // 128-value crossover at 13-24 hits. Use the conservative end by default.
  static constexpr int32_t DEFAULT_BULK_MIN_HITS = 24;
  using PredictedBlockInfo = OrdColumnFormat::PredictedBlockInfo;
  static constexpr int32_t ENDDOC = std::numeric_limits<int32_t>::max();
  static constexpr int64_t ENDINDEX = std::numeric_limits<int64_t>::max();

  class Points;

  struct ForEachOrdStats {
    int64_t pointLoads = 0;
    int64_t bulkLoads = 0;
    int32_t pointBlocks = 0;
    int32_t bulkBlocks = 0;
  };

private:
  inline static std::atomic<int32_t> bulkMinHitsOverride = -1;
  DocsReader docs;  // Maps sparse docs to ranks.
  const char* blocks = nullptr;  // Packed ordinal values.
  const char* blockMeta = nullptr;  // The prediction metadata, if present.
  MonoReader endValueRanks;  // Maps each doc rank to its end value rank.
  int64_t values = 0;  // Number of values in the column.
  int64_t count = 0;  // Number of encoded entries: values, or one per doc in a DOC_ID column.
  uint64_t valuesBytes = 0;  // Payload length, which bounds each PREDICTED block.
  SegmentReadContext context;  // Reports damaged descriptors and ordinals.
  int32_t maxDoc = 0;
  uint32_t minOrdinal = 0;  // 1 unless a sparse DOC_ID column marks missing docs with 0.
  uint32_t ordinalRange = UINT32_MAX;  // The highest valid ordinal minus minOrdinal.
  field_parts::OrdMode mode;
  field_parts::OrdIndexing indexing;
  uint8_t width = 0;  // Bits per DIRECT entry, which stores its ordinal less minOrdinal.
  uint32_t mask = 0;  // Extracts one entry from packed bits.
  bool array = false;  // Values retain their input order and repeats.

  [[noreturn, gnu::cold]] void invalid(std::string_view reason) const { context.invalid(reason, "ordinal column"); }

  // Decoded ordinals index dictionary-sized arrays without a check, so damaged
  // bytes must not get past here: one outside [minOrdinal, numTerms] throws.
  [[gnu::always_inline]] uint32_t checkedOrd(uint64_t ordinal) const {
    if (!OrdColumnFormat::ordInRange(ordinal, minOrdinal, ordinalRange)) [[unlikely]] {
      invalid("encoded ordinal outside the dictionary");
    }
    return (uint32_t)ordinal;
  }

  // The descriptor of PREDICTED block `block`, checked against the payload.
  PredictedBlockInfo checkedBlock(uint64_t block) const {
    PredictedBlockInfo info;
    memcpy(&info, blockMeta + block * sizeof(PredictedBlockInfo), sizeof(info));
    uint64_t span = std::min<uint64_t>(BLOCK_SIZE, (uint64_t)count - block * BLOCK_SIZE);
    if (const char* reason = OrdColumnFormat::invalidBlock(info, span, valuesBytes)) [[unlikely]] invalid(reason);
    return info;
  }

  uint32_t directValueAt(int64_t index) const {
    assert(index >= 0 && index < encodedValues());
    assert(mode == field_parts::OrdMode::DIRECT);
    // The entry stores its ordinal less minOrdinal.
    uint32_t stored = LinearPack::select32(blocks, (uint64_t)index, width, mask);
    if (stored > ordinalRange) [[unlikely]] invalid("encoded ordinal outside the dictionary");
    return stored + minOrdinal;
  }

  // The ordinal at `rankInBlock` of a checked PREDICTED block.
  [[gnu::always_inline]] uint32_t predictedOrd(const PredictedBlockInfo& info, uint32_t rankInBlock) const {
    // A 0-bit block, constant or exactly linear, reads no payload.
    uint32_t residual = info.bits
        ? LinearPack::select32(blocks + info.payloadOffset, rankInBlock, info.bits, LinearPack::mask32(info.bits)) : 0;
    return checkedOrd(OrdColumnFormat::reconstruct(info, rankInBlock, residual));
  }

  uint32_t predictedValueAt(int64_t index) const {
    assert(index >= 0 && index < encodedValues());
    assert(mode == field_parts::OrdMode::PREDICTED);
    return predictedOrd(checkedBlock((uint64_t)index / BLOCK_SIZE), (uint32_t)((uint64_t)index % BLOCK_SIZE));
  }

  uint32_t valueAt(int64_t index) const {
    return mode == field_parts::OrdMode::DIRECT ? directValueAt(index)
                                              : predictedValueAt(index);
  }

  // Point-decodes each doc `visitDocs` hands its visitor (ascending, in a
  // docid-indexed column) and keeps the docs with a value: docsOut and
  // ordsOut get the present pairs in order, and their count is returned. The
  // mode dispatch sits outside the visit, and the loads do not depend on
  // each other, so a sparse domain's column misses overlap.
  template <class VisitDocs>
  int32_t presentOrds(VisitDocs&& visitDocs, int32_t* docsOut,
                      int32_t* ordsOut) const {
    assert(indexing == field_parts::OrdIndexing::DOC_ID);
    int32_t present = 0;
    auto keep = [&](int32_t doc, uint32_t ord) LUXIR_INLINE {
      docsOut[present] = doc;
      ordsOut[present] = (int32_t)ord;
      present += ord != 0;
    };
    if (mode == field_parts::OrdMode::DIRECT) {
      // Locals, not members: the output stores could alias the reader, which
      // would reload the mask on every doc.
      const char* base = blocks;
      uint8_t packedWidth = width;
      uint32_t valueMask = mask;
      uint32_t lowest = minOrdinal, range = ordinalRange;
      visitDocs([&](int32_t doc) LUXIR_INLINE {
        assert(doc >= 0 && doc < encodedValues());
        uint32_t stored = LinearPack::select32(base, (uint64_t)doc, packedWidth, valueMask);
        if (stored > range) [[unlikely]] invalid("encoded ordinal outside the dictionary");
        keep(doc, stored + lowest);
      });
    } else {
      // Ascending docs check each block's descriptor once.
      uint64_t current = UINT64_MAX;
      PredictedBlockInfo info{};
      visitDocs([&](int32_t doc) LUXIR_INLINE {
        assert(doc >= 0 && doc < encodedValues());
        uint64_t block = (uint64_t)doc / BLOCK_SIZE;
        if (block != current) [[unlikely]] {
          info = checkedBlock(block);
          current = block;
        }
        keep(doc, predictedOrd(info, (uint32_t)doc % BLOCK_SIZE));
      });
    }
    return present;
  }

  void openLayout(PostingsReader& reader, const DecodedFieldRecord& fieldInfo) {
    const auto* ord = fieldInfo.ordColumn();
    if (!ord) missingColumn(fieldInfo, "ordinal");
    mode = ord->mode;
    indexing = ord->indexing;
    count = field_parts::OrdColumn::encodedCount(indexing, maxDoc, values);
    valuesBytes = ord->valuesBytes;
    context = segmentReadContext(reader.core(), fieldInfo, ord->location.filenum());
    // The same rule as Points: only a sparse DOC_ID column stores 0, for a missing doc.
    // The record check bounds numTerms by INT32_MAX.
    uint64_t numTerms = fieldInfo.indexedTotals().numTerms;
    minOrdinal = field_parts::OrdColumn::minOrdinal(indexing, fieldInfo.docsWithField == maxDoc);
    if (count && minOrdinal && !numTerms) [[unlikely]] invalid("ordinal column has no terms");
    ordinalRange = numTerms ? (uint32_t)numTerms - minOrdinal : 0;
    width = OrdColumnFormat::directWidth(numTerms, minOrdinal);
    mask = LinearPack::mask32(width);
  }

public:
  OrdColReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo)
      : docs(reader, fieldInfo), values(fieldInfo.numValues), maxDoc(reader.maxDoc()),
        array((fieldInfo.flags & FieldType::MULTI_ARRAY) != 0) {
    openLayout(reader, fieldInfo);
    blocks = reader.core().slice(fieldInfo.ordColumn()->values(), PartKind::COLUMN).data();
    if (auto metadata = fieldInfo.ordBlockMetadata(maxDoc)) {
      blockMeta = reader.core().slice(metadata, PartKind::COLUMN_INDEX).data();
    }
    endValueRanks = MonoReader::openEndValueRanks(reader, fieldInfo);
  }

  // The caller protects the adjacent values and prediction records for this document-addressed read.
  OrdColReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo, const char* bound)
      : docs(fieldInfo.docsWithField, reader.maxDoc()), blocks(bound),
        values(fieldInfo.numValues), maxDoc(reader.maxDoc()),
        array((fieldInfo.flags & FieldType::MULTI_ARRAY) != 0) {
    openLayout(reader, fieldInfo);
    assert(bound && !fieldInfo.endValueRanks());
    assert(fieldInfo.docsWithField == maxDoc || indexing == field_parts::OrdIndexing::DOC_ID);
    if (mode == field_parts::OrdMode::PREDICTED) blockMeta = bound + fieldInfo.ordColumn()->valuesBytes;
  }

  // Raw direct view used by low-level codecs and format tests.
  OrdColReader(const char* encoded, int32_t numDocs, uint8_t width)
      : docs(numDocs), blocks(encoded), values(numDocs), count(numDocs), maxDoc(numDocs),
        ordinalRange(LinearPack::mask32(width)), mode(field_parts::OrdMode::DIRECT),
        indexing(field_parts::OrdIndexing::DOC_ID), width(width), mask(LinearPack::mask32(width)) {}

  int64_t numValues() const noexcept {
    return values;
  }

  int64_t encodedValues() const noexcept {
    return count;
  }

  bool multiArray() const noexcept { return array; }

  bool multiValued() const noexcept {
    return endValueRanks.has_value();
  }

  bool docIdIndexed() const noexcept {
    return indexing == field_parts::OrdIndexing::DOC_ID;
  }

  const DocsReader& docsReader() const noexcept {
    return docs;
  }

  std::pair<int64_t, int64_t> getStartEndValueRank(int32_t docRank) const {
    assert(endValueRanks);
    return endValueRanks.valuesAt(docRank);
  }

  int32_t ordAt(int32_t doc) const {
    assert(doc >= 0 && doc < maxDoc);
    assert(!multiValued());
    uint32_t ord;
    if (indexing == field_parts::OrdIndexing::DOC_ID) {
      ord = valueAt(doc);
    } else if (docs.allRows()) {
      ord = valueAt(doc);
    } else {
      int32_t rank = docs.rankOf(doc);
      if (rank < 0) return 0;
      ord = valueAt(rank);
    }
    return (int32_t)ord;
  }

  // Minimum term ordinal, independent of the stored sequence order.
  int32_t minOrdAt(int32_t doc) const {
    if (multiValued() && array) return selectedArrayOrdAt(doc, false);
    return firstOrdAt(doc);
  }

  // First stored ordinal: the minimum for single-valued and set columns.
  int32_t firstOrdAt(int32_t doc) const {
    if (!multiValued()) return ordAt(doc);
    assert(doc >= 0 && doc < maxDoc);
    assert(indexing == field_parts::OrdIndexing::RANK);

    int32_t docRank = doc;
    if (!docs.allRows()) {
      docRank = docs.rankOf(doc);
      if (docRank < 0) return 0;
    }
    auto [start, end] = getStartEndValueRank(docRank);
    assert(start < end);
    return (int32_t)valueAt(start);
  }

  class PointOrds {
    const OrdColReader& col;

  public:
    explicit PointOrds(const OrdColReader& col) : col(col) {}

    int32_t valueAt(int64_t index) const {
      return (int32_t)col.valueAt(index);
    }

    template<field_parts::OrdMode Mode>
    int32_t valueAt(int64_t index) const {
      uint32_t ord;
      if constexpr (Mode == field_parts::OrdMode::DIRECT) {
        ord = col.directValueAt(index);
      } else {
        static_assert(Mode == field_parts::OrdMode::PREDICTED);
        ord = col.predictedValueAt(index);
      }
      return (int32_t)ord;
    }
  };

  // The `n` values from index `start`, a multiple of BULK_SIZE, in one bulk
  // unpack (n <= BULK_SIZE). A PREDICTED run whose line and widest residual
  // stay in range needs no check per value. Otherwise the range check
  // compares the largest value less minOrdinal once (0 wraps to the top in a
  // positive PREDICTED column), as DIRECT compares its largest stored value.
  void unpack(int64_t start, uint32_t n, uint32_t* out) const {
    assert(start >= 0 && start % BULK_SIZE == 0 && n <= BULK_SIZE);
    assert(start + n <= encodedValues());
    if (mode == field_parts::OrdMode::DIRECT) {
      LinearPack::unpack128(blocks, (uint64_t)start, n, width, mask, out);
      uint32_t highest = 0;
      for (uint32_t i = 0; i < n; i++) {
        highest = std::max(highest, out[i]);
        out[i] += minOrdinal;
      }
      if (highest > ordinalRange) [[unlikely]] invalid("encoded ordinal outside the dictionary");
      return;
    }
    uint64_t block = (uint64_t)start / BLOCK_SIZE;
    uint32_t rankInBlock = (uint32_t)((uint64_t)start % BLOCK_SIZE);
    PredictedBlockInfo info = checkedBlock(block);
    LinearPack::unpack128(blocks + info.payloadOffset, rankInBlock, n,
                          info.bits, LinearPack::mask32(info.bits), out);
    if (n && OrdColumnFormat::predictionsInRange(info, rankInBlock, rankInBlock + n - 1, minOrdinal, ordinalRange))
        [[likely]] {
      for (uint32_t i = 0; i < n; i++) out[i] += (uint32_t)OrdColumnFormat::predict(info, rankInBlock + i);
      return;
    }
    uint64_t highest = 0;
    for (uint32_t i = 0; i < n; i++) {
      uint64_t value = OrdColumnFormat::reconstruct(info, rankInBlock + i, out[i]);
      highest = std::max(highest, value - minOrdinal);
      out[i] = (uint32_t)value;
    }
    if (highest > ordinalRange) [[unlikely]] invalid("encoded ordinal outside the dictionary");
  }

  // presentOrds over ascending `docs`.
  int32_t presentOrdsAt(std::span<const int32_t> docs, int32_t* docsOut,
                        int32_t* ordsOut) const {
    return presentOrds([&](auto&& visit) LUXIR_INLINE {
      for (int32_t doc : docs) visit(doc);
    }, docsOut, ordsOut);
  }

  // presentOrds over the docs set in `words`, where bit i of words[w] is doc
  // docBase + 64 * w + i: the bit scan feeds the decode directly, with no
  // list of docs in between.
  int32_t presentOrdsAtBits(std::span<const uint64_t> words, int32_t docBase,
                            int32_t* docsOut, int32_t* ordsOut) const {
    return presentOrds([&](auto&& visit) LUXIR_INLINE {
      for (size_t w = 0; w < words.size(); w++) {
        int32_t wordBase = docBase + (int32_t)(w * 64);
        for (uint64_t bitsLeft = words[w]; bitsLeft != 0;
             bitsLeft &= bitsLeft - 1) {
          visit(wordBase + std::countr_zero(bitsLeft));
        }
      }
    }, docsOut, ordsOut);
  }

  template<class Stream>
  class BulkValues {
    const Stream& col;
    int64_t decodedStart = -1;
    int64_t decodedEnd = -1;
    uint32_t decoded[BULK_SIZE];

    void decode(int64_t index) {
      decodedStart = (index / BULK_SIZE) * BULK_SIZE;
      decodedEnd = std::min(decodedStart + BULK_SIZE, col.encodedValues());
      col.unpack(decodedStart, (uint32_t)(decodedEnd - decodedStart), decoded);
    }

  public:
    explicit BulkValues(const Stream& col) : col(col) {}

    uint32_t rawAt(int64_t index) {
      assert(index >= 0 && index < col.encodedValues());
      if (index < decodedStart || index >= decodedEnd) decode(index);
      return decoded[index - decodedStart];
    }

    int32_t valueAt(int64_t index) {
      return (int32_t)rawAt(index);
    }
  };
  using BulkOrds = BulkValues<OrdColReader>;

public:
  static int32_t configuredBulkMinHits() {
    int32_t override = bulkMinHitsOverride.load();
    if (override >= 0) return override;

    const char* configured = std::getenv("LUXIR_ORD_BULK_MIN_HITS");
    if (configured == nullptr || *configured == '\0') {
      return DEFAULT_BULK_MIN_HITS;
    }
    std::string_view text(configured);
    int32_t value = -1;
    auto [end, error] = std::from_chars(
        text.data(), text.data() + text.size(), value);
    if (error == std::errc() && end == text.data() + text.size()
        && value >= 0 && value <= (int32_t)BULK_SIZE) {
      return value;
    }
    LOG_WARN("Ignoring invalid LUXIR_ORD_BULK_MIN_HITS='{}'; expected 0..{}",
             configured, BULK_SIZE);
    return DEFAULT_BULK_MIN_HITS;
  }

  static int32_t setBulkMinHitsForTests(int32_t value) {
    assert(value >= -1 && value <= (int32_t)BULK_SIZE);
    return bulkMinHitsOverride.exchange(value);
  }

  // Whether `hits` docs of a `span`-doc block (span <= BULK_SIZE; a tail
  // block is shorter) decode cheaper with one bulk unpack than by point.
  static bool bulkBlock(int32_t hits, int32_t span, int32_t bulkMinHits) {
    return (int64_t)hits * BULK_SIZE >= (int64_t)bulkMinHits * span;
  }

  int32_t LUXIR_NOINLINE selectedArrayOrdAt(int32_t doc, bool descending) const {
    assert(multiValued() && array);
    int32_t rank = doc;
    if (!docs.allRows()) {
      rank = docs.rankOf(doc);
      if (rank < 0) return 0;
    }
    auto [start, end] = getStartEndValueRank(rank);
    BulkOrds ords(*this);
    int32_t selected = ords.valueAt(start);
    for (int64_t i = start + 1; i < end; i++) {
      int32_t ord = ords.valueAt(i);
      selected = descending ? std::max(selected, ord) : std::min(selected, ord);
    }
    return selected;
  }

  class Iterator {
    const OrdColReader& col;
    screaming::BitSet::Iterator docsIter;
    BulkOrds values_;
    int32_t docRank = -1;
    int32_t doc = -1;
    int32_t maxRank = 0;
    bool dense = false;

  public:
    explicit Iterator(const OrdColReader& col)
        : col(col), docsIter(col.docs.bitmapIterator()), values_(col) {
      maxRank = col.docs.docsWithField();
      dense = col.docs.allRows();
    }

    int32_t docId() const noexcept { return doc; }
    int32_t rank() const noexcept { return docRank; }
    BulkOrds& values() noexcept { return values_; }

    int32_t value() {
      assert(!col.multiValued());
      int64_t index = col.indexing == field_parts::OrdIndexing::DOC_ID ? doc : docRank;
      return values_.valueAt(index);
    }

    int32_t advance(int32_t target) {
      if (dense) {
        if (target >= maxRank) {
          doc = ENDDOC;
        } else {
          doc = docRank = target;
        }
      } else {
        doc = docsIter.advance(target);
        docRank = doc == ENDDOC ? maxRank : docsIter.rank();
      }
      return doc;
    }

    int32_t next() {
      if (docRank + 1 >= maxRank) {
        doc = ENDDOC;
        return doc;
      }
      docRank++;
      doc = dense ? doc + 1 : docsIter.next();
      return doc;
    }
  };

  template<bool BulkPredicted = false>
  static void getSingleValues(PostingsReader& postingsReader,
                              const DecodedFieldRecord& fieldInfo,
                              std::ranges::input_range auto&& sortedIds,
                              auto&& callback) {
    OrdColReader reader(postingsReader, fieldInfo);
    assert(!reader.multiValued());
    auto visit = [&](auto&& valueAt) {
      size_t inputIndex = 0;
      for (int32_t doc : sortedIds) {
        int32_t ord = valueAt(doc);
        if (ord != 0) callback(inputIndex, doc, ord);
        inputIndex++;
      }
    };
    if constexpr (BulkPredicted && std::ranges::random_access_range<decltype(sortedIds)> &&
                  std::ranges::sized_range<decltype(sortedIds)>) {
      auto size = std::ranges::size(sortedIds);
      if (reader.mode == field_parts::OrdMode::PREDICTED && reader.indexing == field_parts::OrdIndexing::DOC_ID &&
          size >= BULK_SIZE / 2) {
        auto first = std::ranges::begin(sortedIds);
        if ((uint64_t)(first[size - 1] - *first) + 1 <= 2 * size) {
          BulkOrds ords(reader);
          visit([&](int32_t doc) { return ords.valueAt(doc); });
          return;
        }
      }
    }
    visit([&](int32_t doc) { return reader.ordAt(doc); });
  }


};

// Catalog-only geometry and validation for points in the encoded ordinal stream.
class OrdColReader::Points {
  friend class OrdColReader;
  field_parts::Slice values;
  field_parts::Slice metadata;
  uint64_t count;
  SegmentReadContext context;
  uint32_t minOrdinal; // Zero is reserved unless DOC_ID encodes missing entries.
  uint32_t ordinalRange; // Inclusive upper bound after subtracting minOrdinal.
  uint8_t width;
  bool dense;

  [[noreturn]] void invalid(std::string_view reason) const {
    context.invalid(reason, "ordinal column");
  }

  uint64_t checkedIndex(int64_t index) const {
    if ((uint64_t)index >= count) [[unlikely]] invalid("encoded index outside the column");
    return index;
  }

  static LinearPack::Window pointWindow(uint64_t count, uint64_t index, uint8_t width) {
    if (!width) return LinearPack::window(count, index, count, width);
    uint64_t lastBit = (index + 1) * width;
    uint64_t end = std::min(count, (lastBit + 7) / 8 * 8 / width);
    return LinearPack::window(count, index, end, width);
  }

  [[gnu::always_inline]] int32_t checkedOrd(uint64_t ordinal) const {
    return checkSelectedOrd(ordinal, minOrdinal, ordinalRange, [&] { invalid("encoded ordinal outside the dictionary"); });
  }

  // A DIRECT entry stores its ordinal less minOrdinal.
  [[gnu::always_inline]] int32_t checkedDirectOrd(uint64_t stored) const {
    if (stored > ordinalRange) [[unlikely]] invalid("encoded ordinal outside the dictionary");
    return (int32_t)(stored + minOrdinal);
  }

  [[gnu::always_inline]] static uint64_t reconstruct(
      const PredictedBlockInfo& info, uint32_t rank, uint32_t residual) {
    return OrdColumnFormat::reconstruct(info, rank, residual);
  }

public:
  class Cursor;
  class Projection;
  class DirectValues;
  class ArrayPrediction;

  struct Value {
    LinearPack::Window window;
    field_parts::Slice slice;
  };

  static bool addressableByDoc(const DecodedFieldRecord& field, int32_t maxDoc) {
    return field.ordColumn() && !field.endValueRanks() &&
        (field.docsWithField == maxDoc || field.ordColumn()->indexing == field_parts::OrdIndexing::DOC_ID);
  }

  Points(const field_parts::OrdColumn& column, int32_t maxDoc, int32_t docsWithField,
         int64_t numValues, uint32_t numTerms, SegmentReadContext context = {})
      : values(column.values()), count(field_parts::OrdColumn::encodedCount(column.indexing, maxDoc, numValues)),
        context(context), minOrdinal(field_parts::OrdColumn::minOrdinal(column.indexing, docsWithField == maxDoc)),
        ordinalRange(numTerms ? numTerms - minOrdinal : 0), width(OrdColumnFormat::directWidth(numTerms, minOrdinal)),
        dense(docsWithField == maxDoc) {
    if (count && minOrdinal && !numTerms) [[unlikely]] invalid("ordinal column has no terms");
    metadata = field_parts::ordBlockMetadata(column, count);
  }

  Points(const DecodedFieldRecord& field, const SegmentCore& core, int32_t maxDoc)
      : Points(*field.ordColumn(), maxDoc, field.docsWithField, field.numValues,
               (uint32_t)field.indexedTotals().numTerms,
               segmentReadContext(core, field, field.ordColumn()->location.filenum())) {}

  bool allDocsPresent() const { return dense; }
  bool positiveEntries() const { return minOrdinal != 0; }
  bool predicted() const { return metadata.has_value(); }

  Value directWindow(int64_t index) const {
    if (width && count > (UINT64_MAX - 7) / width) [[unlikely]] invalid("packed bit extent overflows");
    auto window = pointWindow(count, checkedIndex(index), width);
    return {window, values.subSlice(window.offset, window.bytes)};
  }

  Value directWindow(uint64_t first, uint64_t end) const {
    if (predicted() || first >= end || end > count ||
        (width && count > (UINT64_MAX - 7) / width)) [[unlikely]] {
      invalid("invalid DIRECT ordinal window");
    }
    auto window = LinearPack::window(count, first, end, width);
    if (window.offset > values.bytes || window.bytes > values.bytes - window.offset) [[unlikely]] {
      invalid("DIRECT ordinal window exceeds the payload");
    }
    return {window, values.subSlice(window.offset, window.bytes)};
  }

  uint64_t valueCount() const { return count; }

  field_parts::Slice metadataSlice() const { return metadata; }

  field_parts::Slice recordSlice(uint64_t block) const {
    if (block >= metadata.bytes / sizeof(PredictedBlockInfo)) [[unlikely]] invalid("prediction block outside the column");
    return metadata.subSlice(block * sizeof(PredictedBlockInfo), sizeof(PredictedBlockInfo));
  }

  ReadView checkedRecordExtent(ReadView view, uint64_t bytes) const {
    if (view.size() != bytes || !view.data()) [[unlikely]] invalid("prediction record view does not match its extent");
    return view;
  }

  class CheckedBlock {
    friend class Points;
    friend class Cursor;
    friend class Projection;
    friend class ArrayPrediction;
    PredictedBlockInfo info;
    uint64_t number = UINT64_MAX; // Sentinel for an unbound cursor only.
    uint32_t bitsMask;

    CheckedBlock() = default;
    CheckedBlock(PredictedBlockInfo info, uint64_t number)
        : info(info), number(number), bitsMask(LinearPack::mask32(info.bits)) {}

  public:
    const PredictedBlockInfo& record() const { return info; }
    uint64_t block() const { return number; }
    uint32_t mask() const { return bitsMask; }
    const CheckedBlock* previous() const { return number == UINT64_MAX ? nullptr : this; }
  };

  uint64_t predictionEnd(const CheckedBlock& block) const {
    uint64_t span = std::min<uint64_t>(BLOCK_SIZE, count - block.number * BLOCK_SIZE);
    return block.info.payloadOffset + LinearPack::packedByteSize(span, block.info.bits);
  }

  CheckedBlock decodeRecordBounds(uint64_t block, ReadView record) const {
    if (block >= metadata.bytes / sizeof(PredictedBlockInfo) ||
        record.size() != sizeof(PredictedBlockInfo) || !record.data()) [[unlikely]] {
      invalid("prediction record view does not match its extent");
    }
    PredictedBlockInfo info;
    memcpy(&info, record.data(), sizeof(info));
    uint64_t span = std::min<uint64_t>(BLOCK_SIZE, count - block * BLOCK_SIZE);
    if (const char* reason = OrdColumnFormat::invalidBlock(info, span, values.bytes)) [[unlikely]] invalid(reason);
    return CheckedBlock(info, block);
  }

  CheckedBlock decodeRecord(uint64_t block, ReadView record, const CheckedBlock* previous = nullptr) const {
    auto current = decodeRecordBounds(block, record);
    const auto& info = current.record();
    uint64_t end = predictionEnd(current);
    if ((!block && info.payloadOffset) ||
        (block + 1 == metadata.bytes / sizeof(info) && end != values.bytes) ||
        (previous &&
         ((previous->number + 1 == block && predictionEnd(*previous) != info.payloadOffset) ||
          (block + 1 == previous->number && end != previous->info.payloadOffset)))) [[unlikely]] {
      invalid("discontinuous prediction payload");
    }
    return current;
  }

  class Predictions {
    friend class Points;
    const Points& points;
    const char* records; // Base of the validated whole table.

    Predictions(const Points& points, const char* records) : points(points), records(records) {}

  public:
    const Points& geometry() const { return points; }

    CheckedBlock blockAt(uint64_t block, const CheckedBlock* previous = nullptr) const {
      if (block >= points.metadata.bytes / sizeof(PredictedBlockInfo)) [[unlikely]] {
        points.invalid("prediction block outside the column");
      }
      return points.decodeRecord(block, ReadView(records + block * sizeof(PredictedBlockInfo), sizeof(PredictedBlockInfo)),
                                 previous);
    }
    [[gnu::always_inline]] void seek(CheckedBlock& current, uint64_t block) const {
      if (current.block() != block) [[unlikely]] current = blockAt(block, current.previous());
    }

  };

  Predictions bindMetadata(ReadView view) const {
    if (!predicted() || view.size() != metadata.bytes || !view.data()) [[unlikely]] {
      invalid("prediction table view does not match its extent");
    }
    return Predictions(*this, view.data());
  }

  Value residualWindow(uint32_t rank, const CheckedBlock& block) const {
    uint64_t span = std::min<uint64_t>(BLOCK_SIZE, count - block.number * BLOCK_SIZE);
    if (rank >= span) [[unlikely]] invalid("encoded index outside the prediction block");
    auto window = pointWindow(span, rank, block.info.bits);
    return {window, values.subSlice(block.info.payloadOffset + window.offset, window.bytes)};
  }

  Value residualWindow(uint64_t first, uint64_t end, const CheckedBlock& block) const {
    uint64_t base = block.number * BLOCK_SIZE;
    uint64_t span = std::min<uint64_t>(BLOCK_SIZE, count - base);
    if (first < base || first >= end || end - base > span) [[unlikely]] invalid("invalid residual window");
    auto window = LinearPack::window(span, first - base, end - base, block.info.bits);
    return {window, values.subSlice(block.info.payloadOffset + window.offset, window.bytes)};
  }

  int32_t directOrd(int64_t index, const LinearPack::PackedView& view) const {
    return checkedDirectOrd(view.select64(index));
  }

  static int32_t checkSelectedOrd(uint64_t ordinal, uint32_t minimum, uint32_t range, auto&& invalid) {
    if (!OrdColumnFormat::ordInRange(ordinal, minimum, range)) [[unlikely]] invalid();
    return (int32_t)ordinal;
  }

  int32_t predictedOrd(uint32_t rank, const CheckedBlock& block, uint32_t residual = 0) const {
    // Callers select a local rank from a checked point window or cursor.
    if (rank >= BLOCK_SIZE) [[unlikely]] invalid("encoded index outside the prediction block");
    return checkedOrd(reconstruct(block.info, rank, residual));
  }
};

// A value stream over a protected DIRECT payload, independent of document membership.
class OrdColReader::Points::DirectValues {
  const Points& points;
  ReadView payload;
  uint32_t mask;

public:
  DirectValues(const Points& points, ReadView payload)
      : points(points), payload(payload), mask(LinearPack::mask32(points.width)) {
    if (points.predicted() || !points.positiveEntries() || points.count > INT64_MAX ||
        payload.size() != points.values.bytes ||
        (points.width && (points.count > (UINT64_MAX - 7) / points.width ||
                          (points.count * points.width + 7) / 8 > payload.size()))) [[unlikely]] {
      points.invalid("invalid bound DIRECT ordinal payload");
    }
  }

  int64_t encodedValues() const { return (int64_t)points.count; }

  void unpack(int64_t start, uint32_t count, uint32_t* out) const {
    LinearPack::unpack128(payload.data(), (uint64_t)start, count, points.width, mask, out);
    uint32_t highest = 0;
    for (uint32_t i = 0; i < count; i++) {
      highest = std::max(highest, out[i]);
      out[i] += points.minOrdinal;
    }
    if (highest > points.ordinalRange) [[unlikely]] points.invalid("encoded ordinal outside the dictionary");
  }
};

// A checked ordinal stream backed by supplied whole views.
class OrdColReader::Points::Projection {
protected:
  const Points& points;
  ReadView payload;
  uint32_t mask;

  Projection(const Points& points, ReadView payload, uint32_t mask)
      : points(points), payload(payload), mask(mask) {
    if (payload.size() != points.values.bytes) [[unlikely]] points.invalid("ordinal payload view does not match its extent");
  }

public:
  class Bound;

  Projection(const Points& points, ReadView payload)
      : Projection(points, payload, LinearPack::mask32(points.width)) {
    if (points.predicted()) [[unlikely]] points.invalid("direct projection requires a direct column");
  }

  [[gnu::always_inline]] int32_t ordAt(uint32_t index) const {
    points.checkedIndex(index);
    return points.checkedDirectOrd(LinearPack::select32(payload.data(), index, points.width, mask));
  }
};

class OrdColReader::Points::Projection::Bound : private Projection {
  Predictions table;
  CheckedBlock current;

public:
  Bound(Predictions table, ReadView payload) : Projection(table.geometry(), payload, 0), table(table) {}

  [[gnu::always_inline]] int32_t ordAt(uint32_t index) {
    points.checkedIndex(index);
    table.seek(current, index / BLOCK_SIZE);
    uint32_t rank = index % BLOCK_SIZE;
    const auto& info = current.record();
    uint32_t residual = info.bits
        ? LinearPack::select32(payload.data() + info.payloadOffset, rank, info.bits, current.mask()) : 0;
    return points.predictedOrd(rank, current, residual);
  }
};

} // namespace luxir
