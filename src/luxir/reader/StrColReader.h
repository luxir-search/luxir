// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/SegmentCore.h"
#include <exception>
#include <string_view>
#include <optional>
#include <vector>
#include "DocsReader.h"
#include "ColumnRange.h"
#include "ReaderErrors.h"
#include "PostingsReader.h"
#include "IntColReader.h"
#include "luxir/codec/Codec.h"
#include "luxir/codec/LinearPack.h"
#include "luxir/codec/OrdColumnFormat.h"
#include "luxir/store/InputStream.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ShortReadScope.h"
#include "luxir/util/ApiError.h"
#include "luxir/schema/FieldType.h"

namespace luxir {

/// Reader for string/binary column data written by StrColHandler.
///
/// Layout:
///   - column bytes: concatenated raw value bytes, or for a dictionary column
///     the sorted distinct values, with the entry ordinal of each value rank.
/// End byte offsets delimit variable-size strings, and end value ranks delimit
/// multi-valued docs. A single-valued doc holds the value at its doc rank.
class StrColReader {
private:
  DocsReader docs;
  const char* valuesData;                     // Pointer to concatenated string data
  InputFile* valuesInput;                     // File holding valuesData (for read-ahead)
  size_t valuesFileOffset;                    // Offset of valuesData in valuesInput
  std::optional<ReadPart> valuesRead;         // Set when the values are deferred: valuesData is null
  MonoReader endValueRanks;    // per-doc -> end value rank (multi-valued only)
  MonoReader endOffsetReader;  // per-value -> end byte offset (variable-size only)
  MonoReader owners;           // per-value rank -> owning docId (multi-valued reverse map; vectors only)
  PartKind valueKind;
  bool arrayMode = false;
  int64_t values = 0;  // Number of values in the column.
  int32_t fixedSize = -1;                     // -1 for variable size, >= 0 for fixed size
  bool dictionary = false;
  // Dictionary state follows the plain fields so their placement is unchanged.
  int64_t strings = 0;  // Number of byte strings stored: values, or dictionary entries.
  const char* ordBlocks = nullptr;  // Dictionary: the ord column's packed blocks, unless windowed.
  const char* ordMeta = nullptr;    // Dictionary: their predicted block descriptors.
  uint64_t ordBytes = 0;            // Dictionary: the length of the packed blocks.
  SegmentReadContext ordContext;    // Dictionary: reports damaged ordinals.
  // A windowed reader holds only a window of its largest stream: the values
  // of a plain column, the ordinals of a dictionary. A dictionary's entries
  // are bounded (StringDictionary::MAX_ENTRY_BYTES) and read in any order, so
  // they stay whole.
  ColumnRange* window = nullptr;

  uint64_t blockValues(uint64_t block) const {
    return std::min<uint64_t>(OrdColumnFormat::BLOCK_SIZE, (uint64_t)values - block * OrdColumnFormat::BLOCK_SIZE);
  }

  // The descriptor of ordinal block `block`, checked against the payload.
  OrdColumnFormat::PredictedBlockInfo checkedBlock(uint64_t block) const {
    OrdColumnFormat::PredictedBlockInfo info;
    memcpy(&info, ordMeta + block * sizeof(info), sizeof(info));
    if (const char* reason = OrdColumnFormat::invalidBlock(info, blockValues(block), ordBytes)) [[unlikely]] {
      ordContext.invalid(reason, "string dictionary");
    }
    return info;
  }

public:
  /// deferValues leaves the value bytes of a fixed-stride column on a cached
  /// image unpinned (deferredValues()), where pinning the part would fill the
  /// whole column: the caller pins subranges of valuesPart() itself. It does
  /// nothing on a direct image (RAM, a mapping).
  StrColReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo, ColumnRange* input = nullptr,
               bool deferValues = false)
      : docs(reader, fieldInfo),
        valueKind(fieldInfo.type == FieldType::VECTOR ? PartKind::VECTORS : PartKind::COLUMN),
        arrayMode((fieldInfo.flags & FieldType::MULTI_ARRAY) != 0),
        values(fieldInfo.numValues) {
    const auto* bytes = fieldInfo.bytesColumn();
    if (!bytes) missingColumn(fieldInfo, "bytes");
    strings = bytes->storedStrings(values);
    dictionary = bytes->dictionary();
    if (dictionary) {
      auto payload = bytes->ordValues();
      ordBytes = payload.bytes;
      ordContext = segmentReadContext(reader.core(), fieldInfo, bytes->ords.location.filenum());
      ordMeta = reader.core().slice(field_parts::ordBlockMetadata(*bytes, values), PartKind::COLUMN_INDEX).data();
      // Without a payload every block is 0-bit (checkedBlock), so only the
      // descriptors are read.
      if (payload.bytes && input) {
        // The descriptors follow the payload in the same file, so packed
        // reads of the last block may run into them, on a managed pin too.
        window = input;
        payload.bytes += LinearPack::TAIL_PAD;
        window->bind(reader.core().part(payload, PartKind::COLUMN));
      } else if (payload.bytes) {
        ordBlocks = reader.core().slice(payload, PartKind::COLUMN).data();
      }
    }
    if (input && !dictionary) {
      window = input;
      window->bind(reader.core().part(bytes->values, valueKind));
      valuesData = nullptr;
    } else if (deferValues && !dictionary && !bytes->endOffsets && fieldInfo.bytesStride() > 0
               && reader.core().isCached(bytes->values)) {
      valuesRead.emplace(reader.core().part(bytes->values, valueKind));
      valuesData = nullptr;
    } else {
      valuesData = reader.core().slice(bytes->values, valueKind).data();
    }
    valuesInput = reader.core().getFile(bytes->values.location.filenum());
    valuesFileOffset = (size_t)bytes->values.location.offset();

    endValueRanks = MonoReader::openEndValueRanks(reader, fieldInfo);
    if (bytes->endOffsets) {
      auto context = segmentReadContext(reader.core(), fieldInfo, bytes->endOffsets.location.filenum());
      endOffsetReader = MonoReader(reader.core(), bytes->endOffsets, strings, PartKind::COLUMN_INDEX, context.field);
      endOffsetReader.requireLast((int64_t)bytes->values.bytes, context, "last end offset differs from the bytes column length");
    } else {
      fixedSize = fieldInfo.bytesStride();
    }
    owners = MonoReader(reader.core(), fieldInfo.owners(), values, PartKind::COLUMN_INDEX, fieldInfo.name);
  }

  PartKind valuesKind() const { return valueKind; }

  const DocsReader& docsReader() const noexcept {
    return docs;
  }

  int32_t docsWithField() const {
    return docs.docsWithField();
  }

  /// Total number of values across all docs (equals docsWithField() for single-valued).
  int64_t numValues() const {
    return values;
  }

  bool multiValued() const {
    return endValueRanks.has_value();
  }

  bool multiSet() const { return multiValued() && !arrayMode; }

  // Multi-valued string sort selection. A SET reads its edge; an ARRAY scans
  // stored bytes. Callers keep single-valued reads on their existing path.
  std::string_view selectedValue(int32_t docRank, bool maximum, auto& values) const {
    auto [start, end] = getStartEndValueRank(docRank);
    assert(start < end);
    if (multiSet()) return values.valueAt(maximum ? end - 1 : start);
    auto selected = values.valueAt(start);
    for (int64_t rank = start + 1; rank < end; rank++) {
      auto value = values.valueAt(rank);
      if (maximum ? value > selected : value < selected) selected = value;
    }
    return selected;
  }

  bool isFixedSize() const {
    return !endOffsetReader.has_value();
  }

  /// Whether the column stores sorted distinct values and an entry ordinal per value.
  bool dictionaryEncoded() const { return dictionary; }

  /// Number of byte strings stored: the values, or the dictionary entries.
  int64_t storedStrings() const { return strings; }

  /// The dictionary entry of a value rank; the value rank itself in a plain column.
  int64_t entryOf(int64_t valueRank) const {
    assert(valueRank >= 0 && valueRank < values);
    if (!dictionary) return valueRank;
    uint64_t block = (uint64_t)valueRank / OrdColumnFormat::BLOCK_SIZE;
    uint32_t rankInBlock = (uint32_t)((uint64_t)valueRank % OrdColumnFormat::BLOCK_SIZE);
    auto info = checkedBlock(block);
    // A 0-bit block, constant or exactly linear, reads no payload.
    uint32_t residual = 0;
    if (info.bits != 0) {
      const char* packed = window
          ? window->read(info.payloadOffset, LinearPack::packedByteSize(blockValues(block), info.bits) + LinearPack::TAIL_PAD).data()
          : ordBlocks + info.payloadOffset;
      residual = LinearPack::select32(packed, rankInBlock, info.bits, LinearPack::mask32(info.bits));
    }
    // Ordinals are stored from 1, as in an ord column, so a decoded 0 is damage.
    uint64_t value = OrdColumnFormat::reconstruct(info, rankInBlock, residual);
    if (value - 1 >= (uint64_t)strings) [[unlikely]] ordContext.invalid("entry ordinal outside the dictionary", "string dictionary");
    return (int64_t)(value - 1);
  }

  /// Number of ordinal blocks of a dictionary column, 0 for a plain one.
  uint64_t ordBlockCount() const {
    if (!dictionary) return 0;
    return ((uint64_t)values + OrdColumnFormat::BLOCK_SIZE - 1) / OrdColumnFormat::BLOCK_SIZE;
  }

  /// Bounds [lo, hi] on the entries of ordinal block `block`, from its
  /// descriptor alone (OrdColumnFormat::blockBounds).
  std::pair<int64_t, int64_t> ordBlockBounds(uint64_t block) const {
    assert(block < ordBlockCount());
    auto [lo, hi] = OrdColumnFormat::blockBounds(checkedBlock(block), blockValues(block));
    return {std::max<int64_t>(0, lo - 1), std::min<int64_t>(strings - 1, hi - 1)};
  }

  /// A stored string: a value of a plain column, an entry of a dictionary.
  /// Works on a windowed reader too, where the view lasts until its next read.
  std::string_view stringAt(int64_t index) const {
    auto [start, end] = stringOffsets(index);
    if (window && !dictionary) {
      auto view = window->read((uint64_t)start, (uint64_t)(end - start));
      return {view.data(), view.size()};
    }
    return std::string_view(valuesData + start, end - start);
  }

  /// The entry a dictionary doc selects for sorting: its smallest value's, or
  /// with `maximum` its largest's. Entries sort as their bytes do.
  int64_t selectedEntry(int32_t docRank, bool maximum) const {
    assert(dictionary);
    if (!multiValued()) return entryOf(docRank);
    auto [start, end] = getStartEndValueRank(docRank);
    assert(start < end);
    if (multiSet()) return entryOf(maximum ? end - 1 : start);
    int64_t selected = entryOf(start);
    for (int64_t rank = start + 1; rank < end; rank++) {
      int64_t entry = entryOf(rank);
      if (maximum ? entry > selected : entry < selected) selected = entry;
    }
    return selected;
  }

  /// The first dictionary entry not below `value`, and whether it equals it.
  std::pair<int64_t, bool> lowerBoundEntry(std::string_view value) const {
    assert(dictionary);
    int64_t lo = 0, hi = strings;
    while (lo < hi) {
      int64_t mid = lo + (hi - lo) / 2;
      if (stringAt(mid) < value) lo = mid + 1;
      else hi = mid;
    }
    return {lo, lo < strings && stringAt(lo) == value};
  }

  /// Byte range of the dictionary entry a value rank selects.
  LUXIR_NOINLINE std::pair<int64_t, int64_t> entryOffsets(int64_t valueRank) const {
    return stringOffsets(entryOf(valueRank));
  }

  /// Byte range of a stored string: a value of a plain column, an entry of a dictionary.
  LUXIR_INLINE std::pair<int64_t, int64_t> stringOffsets(int64_t index) const {
    assert(index >= 0 && index < strings);
    if (endOffsetReader) return endOffsetReader.valuesAt(index);
    return {index * fixedSize, (index + 1) * fixedSize};
  }

  /// For multi-valued fields, returns the endValueRanks which maps per-doc-rank ->
  /// end value rank (cumulative count).  Use MonoReader::valuesAt(docRank) to get
  /// [startValueRank, endValueRank) for a doc.  Returns nullptr for single-valued fields.
  /// Binary-searching the returned reader gives the inverse mapping (valueRank -> docRank),
  /// needed e.g. for vector-index chunk -> doc resolution.
  /// Valid as long as this StrColReader is valid.
  MonoReader* getEndValueRankReader() {
    return endValueRanks ? &endValueRanks : nullptr;
  }

  /// For variable-size fields, returns the endOffsetReader which maps per-value-rank ->
  /// end byte offset.  Returns nullptr for fixed-size fields; use fixedValueSize() instead.
  /// Valid as long as this StrColReader is valid.
  MonoReader* getEndOffsetReader() {
    return endOffsetReader ? &endOffsetReader : nullptr;
  }

  /// Reverse map per-value rank -> owning segment-local docId.  Present only for
  /// multi-valued columns that opted in at write time (vector fields).  nullptr for
  /// single-valued fields (where valueRank == docRank) and non-vector columns.
  /// Valid as long as this StrColReader is valid.
  MonoReader* ownerIndex() {
    return owners ? &owners : nullptr;
  }

  /// True when the value bytes were not pinned (see the constructor).
  bool deferredValues() const { return valuesRead.has_value(); }
  /// Deferred columns: the values part, whose subranges the caller pins.
  const ReadPart& valuesPart() const { return *valuesRead; }

  /// The file holding the value bytes and their offset in it, for read-ahead.
  InputFile* valuesFile() const { return valuesInput; }
  size_t valuesOffset() const { return valuesFileOffset; }

  /// Fixed value size for fixed-size fields; -1 for variable size.
  int32_t fixedValueSize() const {
    return fixedSize;
  }

  /// Get the value at a given global value rank (0..numValues()-1).
  // Keep fixed-size column access in scan loops independent of the TU inline budget.
  LUXIR_INLINE std::string_view valueAt(int64_t valueRank) const {
    auto [start, end] = valueOffsets(valueRank);
    return std::string_view(valuesData + start, end - start);
  }

  LUXIR_INLINE std::pair<int64_t, int64_t> valueOffsets(int64_t rank) const {
    if (dictionary) [[unlikely]] return entryOffsets(rank);
    return stringOffsets(rank);
  }

  /// For single-valued fields, get the value for the doc at a given doc rank.
  std::string_view singleValueAt(int32_t docRank) const {
    assert(!multiValued());
    return valueAt(docRank);
  }

  /// singleValueAt for a caller that knows the column is plain.
  LUXIR_INLINE std::string_view plainSingleValueAt(int32_t docRank) const {
    assert(!multiValued() && !dictionary);
    auto [start, end] = stringOffsets(docRank);
    return std::string_view(valuesData + start, end - start);
  }

  /// For multi-valued fields, get the [startValueRank, endValueRank) range for a doc.
  std::pair<int64_t, int64_t> getStartEndValueRank(int32_t docRank) const {
    assert(multiValued());
    return endValueRanks.valuesAt(docRank);
  }

  /// Per-doc value accessor for sparse doc access patterns (e.g. top-K hits).
  /// For each matched doc the caller typically reads all values in the doc's rank
  /// range - those reads cluster in the endOffsetReader, so caching a sub-block of
  /// offsets avoids repeated block decodes.  Internally wraps MonoReader::BulkValues
  /// over the endOffsetReader (variable-size); for fixed-size columns it degrades to
  /// pointer arithmetic.
  ///
  /// Use this over the non-caching StrColReader::valueAt() for multi-value fields
  /// where you retrieve all values for a document.
  ///
  /// For high-density access (iterating every doc in the segment) a future BulkValues
  /// class that also bulks the endValueRanks would be a better fit.
  ///
  /// Valid as long as the parent StrColReader is valid.  Not thread-safe (one cache
  /// slot); callers that need concurrent access should construct one per thread.
  class DocValues {
    std::optional<MonoReader::BulkValues> offsets;  // absent for fixed-size
    const StrColReader& reader;
    const char* valuesData;
    int64_t values;  // Number of values in the column.
    int32_t fixedSize;
  public:
    DocValues(const StrColReader& reader)
      : reader(reader), valuesData(reader.valuesData), values(reader.values), fixedSize(reader.fixedSize) {
      if (reader.endOffsetReader) {
        offsets.emplace(reader.endOffsetReader);
      }
    }

    int64_t numValues() const { return values; }

    std::string_view valueAt(int64_t valueRank) {
      assert(valueRank >= 0 && valueRank < values);
      // A dictionary's entries are not in value-rank order, so its offsets are
      // read where the entry lands rather than through the bulk window.
      if (reader.dictionary) return reader.valueAt(valueRank);
      if (!offsets) {
        int64_t startOffset = valueRank * fixedSize;
        return std::string_view(valuesData + startOffset, fixedSize);
      }
      // MonoReader::BulkValues::valueAt caches a 128-value sub-block.  valueRank-1 and
      // valueRank usually land in the same cache window, so this is one block decode
      // (on miss) plus two array reads.
      int64_t startOffset = valueRank > 0 ? offsets->valueAt(valueRank - 1) : 0;
      int64_t endOffset = offsets->valueAt(valueRank);
      return std::string_view(valuesData + startOffset, endOffset - startOffset);
    }
  };

  /// Iterator over documents with string values.
  class DocIterator {
  private:
    const StrColReader& reader;
    screaming::BitSet::Iterator docsIter;
    int32_t docRank = -1;
    int32_t doc = -1;
    int32_t maxRank;
    bool dense;

  public:
    static constexpr int32_t ENDDOC = std::numeric_limits<int32_t>::max();

    DocIterator(const StrColReader& reader) :
      reader(reader),
      docsIter(reader.docs.bitmapIterator()),
      maxRank(reader.docsWithField()),
      dense(reader.docs.allRows())
    {
    }

    int32_t docId() const {
      return doc;
    }

    int32_t rank() const {
      return docRank;
    }

    /// For single-valued fields, the value for the current doc.
    /// For multi-valued fields, use values() to iterate the doc's values.
    std::string_view value() const {
      return reader.singleValueAt(docRank);
    }

    /// For multi-valued fields, the [startValueRank, endValueRank) range for the current doc.
    std::pair<int64_t, int64_t> valueRange() const {
      return reader.getStartEndValueRank(docRank);
    }

    /// Advance to target docid or the next docid >= target.
    int32_t advance(int32_t target) {
      if (dense) {
        if (target >= maxRank) {
          doc = ENDDOC;
        } else {
          doc = docRank = target;
        }
      } else {
        doc = docsIter.advance(target);
        docRank = docsIter.rank();
      }
      return doc;
    }

    /// Move to the next document with a value.
    int32_t next() {
      if (docRank >= maxRank - 1) {
        doc = ENDDOC;
        return doc;
      }
      docRank++;

      if (dense) {
        doc++;
      } else {
        doc = docsIter.next();
      }

      return doc;
    }
  };

  using Iterator = DocIterator;

  /// Get string values for a sorted range of docids (single-valued fields).
  /// Calls callback(size_t input_index, int32_t docid, std::string_view value) for each docid that has a value.
  /// On a cached image a fixed-size column pins only the returned rows
  /// (readFound()); the view is valid during the callback.
  static void getValues(MemPool& pool, PostingsReader& postingsReader,
                        const DecodedFieldRecord& fieldInfo, std::ranges::input_range auto&& sortedDocIds, auto&& callback) {
    StrColReader strColReader(postingsReader, fieldInfo, nullptr, true);
    if (strColReader.deferredValues()) {
      size_t size = (size_t)strColReader.fixedSize;
      strColReader.readFound(sortedDocIds, [&](const FoundDoc& doc, const char* bytes) {
        callback(doc.idx, doc.docid, std::string_view(bytes, size));
      });
      return;
    }
    StrColReader::Iterator iter(strColReader);

    int32_t foundid = -1;
    size_t idx = 0;
    for (int32_t docid : sortedDocIds) {
      if (foundid < docid) {
        foundid = iter.advance(docid);
      }
      if (foundid == docid) {
        callback(idx, docid, iter.value());
      } else if (foundid == StrColReader::Iterator::ENDDOC) {
        break;
      }
      idx++;
    }
  }

  /// Get multi-valued string values for a sorted range of docids.
  /// Calls callback(size_t input_index, int32_t docid, std::string_view value, int64_t valIdx, int64_t numValues)
  /// for each value of each docid that has values.  Within-doc value access goes through
  /// DocValues so consecutive values share a block decode.  The endValueRanks is still
  /// accessed sparsely (once per matched doc), appropriate for top-K style callers.
  /// Deferred fixed-size columns read as getValues() does, a doc's values together.
  static void getMultiValues(MemPool& pool, PostingsReader& postingsReader,
                        const DecodedFieldRecord& fieldInfo, std::ranges::input_range auto&& sortedDocIds, auto&& callback) {
    StrColReader strColReader(postingsReader, fieldInfo, nullptr, true);
    if (strColReader.deferredValues()) {
      size_t size = (size_t)strColReader.fixedSize;
      strColReader.readFound(sortedDocIds, [&](const FoundDoc& doc, const char* bytes) {
        int64_t numValues = doc.end - doc.start;
        for (int64_t v = 0; v < numValues; v++) {
          callback(doc.idx, doc.docid, std::string_view(bytes + (size_t)v * size, size), v, numValues);
        }
      });
      return;
    }
    StrColReader::Iterator iter(strColReader);
    StrColReader::DocValues docValues(strColReader);

    int32_t foundid = -1;
    size_t idx = 0;
    for (int32_t docid : sortedDocIds) {
      if (foundid < docid) {
        foundid = iter.advance(docid);
      }
      if (foundid == docid) {
        auto [startValueRank, endValueRank] = iter.valueRange();
        int64_t numValues = endValueRank - startValueRank;
        for (int64_t v = 0; v < numValues; v++) {
          callback(idx, docid, docValues.valueAt(startValueRank + v), v, numValues);
        }
      } else if (foundid == StrColReader::Iterator::ENDDOC) {
        break;
      }
      idx++;
    }
  }

private:
  // A doc getValues()/getMultiValues() found on a deferred column: its input
  // index, its docid and its value ranks [start, end).
  struct FoundDoc {
    size_t idx;
    int32_t docid;
    int64_t start, end;
  };

  // Deferred columns: finds the docs of sortedDocIds that have values and
  // pins just their rows, one range per doc, in one read round. Then calls
  // emit(doc, bytes) in input order, where bytes holds the doc's
  // (end - start) * fixedSize value bytes and is valid during the call. A
  // round the request's pin limit refuses is retried over fewer docs at a
  // time, each round released before the next.
  void readFound(std::ranges::input_range auto&& sortedDocIds, auto&& emit) const {
    assert(deferredValues() && fixedSize > 0);
    std::vector<FoundDoc> found;
    Iterator iter(*this);
    int32_t foundid = -1;
    size_t idx = 0;
    for (int32_t docid : sortedDocIds) {
      if (foundid < docid) {
        foundid = iter.advance(docid);
      }
      if (foundid == docid) {
        auto [start, end] = multiValued() ? iter.valueRange() : std::pair<int64_t, int64_t>{iter.rank(), iter.rank() + 1};
        if (start < end) found.push_back({idx, docid, start, end});
      } else if (foundid == Iterator::ENDDOC) {
        break;
      }
      idx++;
    }

    std::vector<size_t> slots;
    std::vector<const char*> rows;
    size_t batch = found.size();
    for (size_t at = 0; at < found.size();) {
      size_t until = std::min(found.size(), at + batch);
      ShortReadScope pins;
      try {
        ReadRound round(pins.scope());
        slots.clear();
        rows.clear();
        for (size_t i = at; i < until; i++) {
          const auto& doc = found[i];
          // A repeated docid reads the row of its first occurrence.
          if (i > at && found[i - 1].docid == doc.docid) {
            slots.push_back(slots.back());
            continue;
          }
          slots.push_back(round.require(valuesRead->subrange((uint64_t)doc.start * (uint64_t)fixedSize,
                                                             (uint64_t)(doc.end - doc.start) * (uint64_t)fixedSize)));
        }
        round.submit();
        round.wait();
        for (size_t slot : slots) {
          if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
          rows.push_back(round.view(slot).data());
        }
        round.adopt();
      } catch (const ResourceExhaustedError& e) {
        if (e.code != "request_pin_limit_exceeded" || until - at == 1) throw;
        batch = (until - at) / 2;
        continue;
      }
      for (size_t i = at; i < until; i++) emit(found[i], rows[i - at]);
      at = until;
    }
  }
};

} // end namespace luxir
