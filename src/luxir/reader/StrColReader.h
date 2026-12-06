// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/SegmentCore.h"
#include <algorithm>
#include <memory>
#include <string_view>
#include <vector>
#include <optional>
#include "DocsReader.h"
#include "ColumnRange.h"
#include "ReaderErrors.h"
#include "PostingsReader.h"
#include "IntColReader.h"
#include "luxir/codec/Codec.h"
#include "luxir/store/InputStream.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadRound.h"
#include "luxir/schema/FieldType.h"

namespace luxir {

/// Reader for string/binary column data written by StrColHandler.
///
/// Layout:
///   - column bytes: concatenated raw value bytes.
/// End byte offsets delimit variable-size strings, and end value ranks delimit
/// multi-valued docs. A single-valued doc holds the value at its doc rank.
class StrColReader {
private:
  DocsReader docs;
  const char* valuesData;                     // Pointer to concatenated string data
  InputFile* valuesInput;                     // File holding valuesData (for read-ahead)
  size_t valuesFileOffset;                    // Offset of valuesData in valuesInput
  bool deferred = false;                      // valuesData is null: the values are pinned by range
  std::optional<ReadPart> valuesRead;         // deferred only: the values part, for range pins
  size_t valuesBytes = 0;                     // Length of the values part
  SegmentCore* core = nullptr;                // For a deferred variable-size column's end offsets
  field_parts::Slice endOffsets;              // Deferred variable-size: the end offsets, read by rank
  SegmentReadContext endOffsetsContext;
  MonoReader endValueRanks;    // per-doc -> end value rank (multi-valued only)
  MonoReader endOffsetReader;  // per-value -> end byte offset (variable-size only)
  MonoReader owners;           // per-value rank -> owning docId (multi-valued reverse map; vectors only)
  PartKind valueKind;
  bool arrayMode = false;
  int64_t values = 0;  // Number of values in the column.
  int32_t fixedSize = -1;                     // -1 for variable size, >= 0 for fixed size

public:
  /// deferValues: leave the value bytes unpinned (valuesData stays null; the
  /// caller pins ranges of valuesPart() itself). It applies to a column of
  /// fixed-size, non-empty values or of variable-size values on a cached
  /// image, where pinning the part would fill the whole column; on a direct
  /// image (RAM, a mapping) the values are mapped as usual and
  /// deferredValues() is false. A deferred variable-size column does not open
  /// its end offsets either: getValues() and getMultiValues() read them by rank.
  StrColReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo, ColumnRange* window = nullptr,
               bool deferValues = false)
      : docs(reader, fieldInfo),
        valueKind(fieldInfo.type == FieldType::VECTOR ? PartKind::VECTORS : PartKind::COLUMN),
        arrayMode((fieldInfo.flags & FieldType::MULTI_ARRAY) != 0),
        values(fieldInfo.numValues) {
    const auto* bytes = fieldInfo.bytesColumn();
    if (!bytes) missingColumn(fieldInfo, "bytes");
    deferred = deferValues && !window && (bytes->endOffsets || fieldInfo.bytesStride() > 0)
               && reader.core().isCached(bytes->values);
    valuesBytes = (size_t)bytes->values.bytes;
    if (window) window->bind(reader.core().part(bytes->values, valueKind));
    if (deferred) valuesRead.emplace(reader.core().part(bytes->values, valueKind));
    valuesData = window || deferred ? nullptr : reader.core().slice(bytes->values, valueKind).data();
    valuesInput = reader.core().getFile(bytes->values.location.filenum());
    valuesFileOffset = (size_t)bytes->values.location.offset();

    endValueRanks = MonoReader::openEndValueRanks(reader, fieldInfo);
    if (bytes->endOffsets && deferred) {
      core = &reader.core();
      endOffsets = bytes->endOffsets;
      endOffsetsContext = segmentReadContext(reader.core(), fieldInfo, bytes->endOffsets.location.filenum());
    } else if (bytes->endOffsets) {
      auto context = segmentReadContext(reader.core(), fieldInfo, bytes->endOffsets.location.filenum());
      endOffsetReader = MonoReader(reader.core(), bytes->endOffsets, values, PartKind::COLUMN_INDEX, context.field);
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
    return fixedSize >= 0;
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
  bool deferredValues() const { return deferred; }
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

  std::pair<int64_t, int64_t> valueOffsets(int64_t rank) const {
    assert(rank >= 0 && rank < values);
    if (endOffsetReader) return endOffsetReader.valuesAt(rank);
    return {rank * fixedSize, (rank + 1) * fixedSize};
  }

  /// For single-valued fields, get the value for the doc at a given doc rank.
  std::string_view singleValueAt(int32_t docRank) const {
    assert(!multiValued());
    return valueAt(docRank);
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
    const char* valuesData;
    int64_t values;  // Number of values in the column.
    int32_t fixedSize;
  public:
    DocValues(const StrColReader& reader)
      : valuesData(reader.valuesData), values(reader.values), fixedSize(reader.fixedSize) {
      if (reader.endOffsetReader) {
        offsets.emplace(reader.endOffsetReader);
      }
    }

    int64_t numValues() const { return values; }

    std::string_view valueAt(int64_t valueRank) {
      assert(valueRank >= 0 && valueRank < values);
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
  /// On a cached image, only the returned values are pinned, in one round
  /// (after one round of their end offsets for a variable-size column); the
  /// view is valid during the callback.
  static void getValues(MemPool& pool, PostingsReader& postingsReader,
                        const DecodedFieldRecord& fieldInfo, std::ranges::input_range auto&& sortedDocIds, auto&& callback) {
    StrColReader strColReader(postingsReader, fieldInfo, nullptr, true);
    if (strColReader.deferred) {
      PinnedValues pinned;
      strColReader.pinValues(sortedDocIds, pinned);
      for (const auto& doc : pinned.found) callback(doc.idx, doc.docid, strColReader.pinnedValue(pinned, doc, doc.start));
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
  /// Deferred columns read as getValues() does.
  static void getMultiValues(MemPool& pool, PostingsReader& postingsReader,
                        const DecodedFieldRecord& fieldInfo, std::ranges::input_range auto&& sortedDocIds, auto&& callback) {
    StrColReader strColReader(postingsReader, fieldInfo, nullptr, true);
    if (strColReader.deferred) {
      PinnedValues pinned;
      strColReader.pinValues(sortedDocIds, pinned);
      for (const auto& doc : pinned.found) {
        int64_t numValues = doc.end - doc.start;
        for (int64_t v = 0; v < numValues; v++) {
          callback(doc.idx, doc.docid, strColReader.pinnedValue(pinned, doc, doc.start + v), v, numValues);
        }
      }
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
  // A doc getValues()/getMultiValues() found: its input index, its value
  // ranks [start, end), the view of their bytes (NO_VIEW when they are empty)
  // and, for a variable-size column, the index in PinnedValues::bounds of its
  // start offset (its end - start value end offsets follow).
  struct FoundDoc {
    size_t idx;
    int32_t docid;
    int64_t start, end;
    size_t view;
    size_t bound;
  };
  static constexpr size_t NO_VIEW = SIZE_MAX;

  // The found docs and the pinned bytes of their values. The views stay valid
  // while `pins` lives.
  struct PinnedValues {
    std::vector<FoundDoc> found;
    std::vector<int64_t> bounds;  // byte offsets in the values part (variable size)
    std::vector<ReadView> views;
    std::unique_ptr<OperationReadScope> pins;
  };

  // Deferred columns: finds the docs of sortedDocIds that have values and
  // pins their values in one round (one range per doc). A variable-size
  // column first reads the end offsets of those values by rank.
  void pinValues(std::ranges::input_range auto&& sortedDocIds, PinnedValues& pinned) const {
    assert(deferred);
    auto& found = pinned.found;
    Iterator iter(*this);
    int32_t foundid = -1;
    size_t idx = 0;
    for (int32_t docid : sortedDocIds) {
      if (foundid < docid) {
        foundid = iter.advance(docid);
      }
      if (foundid == docid) {
        auto [start, end] = multiValued() ? iter.valueRange() : std::pair<int64_t, int64_t>{iter.rank(), iter.rank() + 1};
        if (start < end) found.push_back({idx, docid, start, end, NO_VIEW, 0});
      } else if (foundid == Iterator::ENDDOC) {
        break;
      }
      idx++;
    }
    if (found.empty()) return;

    std::vector<ReadRange> ranges;
    if (fixedSize > 0) {
      for (size_t i = 0; i < found.size(); i++) {
        // A repeated docid reads the view of its first occurrence.
        if (i > 0 && found[i - 1].docid == found[i].docid) {
          found[i].view = found[i - 1].view;
          continue;
        }
        found[i].view = ranges.size();
        ranges.push_back(valuesRead->subrange((uint64_t)found[i].start * (uint64_t)fixedSize,
                                              (uint64_t)(found[i].end - found[i].start) * (uint64_t)fixedSize));
      }
    } else {
      readBounds(pinned);
      for (size_t i = 0; i < found.size(); i++) {
        if (i > 0 && found[i - 1].docid == found[i].docid) {
          found[i].view = found[i - 1].view;
          continue;
        }
        int64_t first = pinned.bounds[found[i].bound];
        int64_t last = pinned.bounds[found[i].bound + (size_t)(found[i].end - found[i].start)];
        if (last > first) {
          found[i].view = ranges.size();
          ranges.push_back(valuesRead->subrange((uint64_t)first, (uint64_t)(last - first)));
        }
      }
    }
    pinRanges(ranges, pinned);
  }

  // Reads the byte offsets that delimit the found docs' values into
  // pinned.bounds, in one pass over the end offsets that fills only the blocks
  // holding them, and checks them against the values part. The last end
  // offset is read along with them and checked, as the direct path does on open.
  void readBounds(PinnedValues& pinned) const {
    std::vector<int64_t> ranks;
    for (const auto& doc : pinned.found) {
      for (int64_t rank = std::max<int64_t>(doc.start - 1, 0); rank < doc.end; rank++) ranks.push_back(rank);
    }
    ranks.push_back(values - 1);
    std::ranges::sort(ranks);
    auto dupes = std::ranges::unique(ranks);
    ranks.erase(dupes.begin(), dupes.end());
    std::vector<int64_t> offsets(ranks.size());
    MonoReader::readRanks(*core, endOffsets, values, endOffsetsContext, ranks, offsets);
    // Runs only when a requested doc has values: a corrupt column is caught on
    // the first read that touches its offsets.
    if (offsets.back() != (int64_t)valuesBytes) {
      endOffsetsContext.invalid("last end offset differs from the bytes column length");
    }
    auto offsetAt = [&](int64_t rank) {
      if (rank < 0) return (int64_t)0;
      return offsets[(size_t)(std::ranges::lower_bound(ranks, rank) - ranks.begin())];
    };
    for (auto& doc : pinned.found) {
      doc.bound = pinned.bounds.size();
      for (int64_t rank = doc.start - 1; rank < doc.end; rank++) {
        int64_t offset = offsetAt(rank);
        if (offset < (pinned.bounds.size() > doc.bound ? pinned.bounds.back() : 0) || offset > (int64_t)valuesBytes) {
          endOffsetsContext.invalid("end offsets are not monotonic within the bytes column");
        }
        pinned.bounds.push_back(offset);
      }
    }
  }

  static void pinRanges(std::span<const ReadRange> ranges, PinnedValues& pinned) {
    if (ranges.empty()) return;
    pinned.pins = std::make_unique<OperationReadScope>();
    ReadRound round(pinned.pins->scope);
    std::vector<size_t> slots;
    slots.reserve(ranges.size());
    for (const auto& range : ranges) slots.push_back(round.require(range));
    round.submit();
    round.wait();
    pinned.views.reserve(ranges.size());
    for (size_t slot : slots) {
      if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
      pinned.views.push_back(round.view(slot));
    }
    round.adopt();
  }

  std::string_view pinnedValue(const PinnedValues& pinned, const FoundDoc& doc, int64_t valueRank) const {
    assert(doc.start <= valueRank && valueRank < doc.end);
    if (fixedSize > 0) {
      return std::string_view(pinned.views[doc.view].data() + (valueRank - doc.start) * fixedSize, (size_t)fixedSize);
    }
    const int64_t* bounds = pinned.bounds.data() + doc.bound;
    int64_t begin = bounds[valueRank - doc.start], end = bounds[valueRank - doc.start + 1];
    if (begin == end) return {};
    return std::string_view(pinned.views[doc.view].data() + (begin - bounds[0]), (size_t)(end - begin));
  }
};

} // end namespace luxir
