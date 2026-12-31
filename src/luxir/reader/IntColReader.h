// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ColumnRange.h"

#include "luxir/reader/SegmentCore.h"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>

#include "DocsReader.h"
#include "ReaderErrors.h"
#include "MonoReader.h"
#include "PostingsReader.h"
#include "luxir/codec/NumColumn.h"
#include "luxir/codec/LinearPack.h"
#include "luxir/store/InputStream.h"

namespace luxir {

// Some logical columns have multiple underlying columns implementing them:
// A sparse multi-valued integer column:
//   1) a dense array of single integer values (usually compressed)
//   2) a monotonic array that gives the start (or end) index into (1) for docs that have a value
//   3) a screaming bitset of docs containing the field
//
class IntColReader {
public:
  static constexpr uint32_t BLOCK_SIZE = NumColumn::BLOCK_SIZE;
  // Sentinel values.  ENDDOC is used when indexing documents, since there are only 2B in a segment.
  constexpr static int32_t ENDDOC = std::numeric_limits<int32_t>::max();

  // ENDINDEX is used when indexing values, since there can be more than 2B in a segment due to multi-valued fields.
  constexpr static int64_t ENDINDEX = std::numeric_limits<int64_t>::max();

  using NumericBlockInfo = NumBlockInfo;

private:
  DocsReader docs;
  NumColumn values;
  std::span<const char> payload;
  uint64_t payloadSize = 0;
  ColumnRange* window = nullptr;
  NumColumnFormat::LeafMeta leaves;
  MonoReader endValueRanks;  // exists if multi-valued.
  bool arrayMode = false;


public:
  // Operation-scoped view of a stored numeric column's index. Open the
  // value blocks on first decode; metadata-only consumers need no payload.
  class Index {
    SegmentCore& core;
    const field_parts::NumberColumn& column;
    const char* directory;
    NumColumnFormat::LeafMeta leaves;
    std::optional<NumColumn> values;

  public:
    Index(PostingsReader& reader, const DecodedFieldRecord& info)
        : Index(reader, info, *info.numberColumn()) {}

    Index(PostingsReader& reader, const DecodedFieldRecord& info, const field_parts::NumberColumn& number)
        : core(reader.core()), column(number) {
      auto part = column.index();
      auto bytes = core.slice(part, PartKind::COLUMN_INDEX);
      directory = bytes.data();
      leaves = readNumericLeafMeta(bytes, info.numValues, segmentReadContext(core, info, part.location.filenum()));
    }

    const NumColumnFormat::LeafMeta& leafMeta() const { return leaves; }

    NumColumn bindValues(const char* blocks) const { return {blocks, directory, leaves.numValues()}; }

    const NumColumn& openValues() {
      if (!values) {
        auto blocks = core.slice(column.blocks(), PartKind::COLUMN);
        values = bindValues(blocks.data());
      }
      return *values;
    }
  };

  IntColReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo, ColumnRange* input = nullptr)
      : IntColReader(reader, fieldInfo, fieldInfo.numberColumn(), input) {}

  IntColReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo,
               const field_parts::ValueEnds& ends, ColumnRange* input = nullptr)
      : IntColReader(reader, fieldInfo, &ends.number, input) {}

private:
  IntColReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo,
               const field_parts::NumberColumn* number, ColumnRange* input)
      : docs(reader, fieldInfo), window(input),
        arrayMode((fieldInfo.flags & FieldType::MULTI_ARRAY) != 0) {
    if (!number) missingColumn(fieldInfo, "number");
    if (window) {
      // The block directory follows these bytes in the same file. Packed
      // decoders may read into it at the last block, including on a managed pin.
      auto padded = number->blocks();
      padded.bytes += LinearPack::TAIL_PAD;
      window->bind(reader.core().part(padded, PartKind::COLUMN));
    }
    else payload = reader.core().slice(number->blocks(), PartKind::COLUMN);
    payloadSize = number->blocks().bytes;
    Index index(reader, fieldInfo, *number);
    leaves = index.leafMeta();
    values = index.bindValues(payload.data());
    endValueRanks = MonoReader::openEndValueRanks(reader, fieldInfo);
  }

public:
  IntColReader(std::span<const char> blocks, std::span<const char> index, int64_t numValues)
      : docs((int32_t)numValues), payload(blocks), payloadSize(blocks.size()) {
    leaves = readNumericLeafMeta(index, numValues);
    values = NumColumn(blocks.data(), index.data(), numValues);
  }

  IntColReader(PostingsReader& reader, const DecodedFieldRecord& field, ReadView bitmap,
               ReadView ends, ReadView directory, ReadView blocks)
      : docs(bitmap, field.docsWithField, reader.maxDoc(),
             segmentReadContext(reader.core(), field, field.docsBitmap().location.filenum())),
        values(blocks.data(), directory.data(), field.numValues), payload(blocks), payloadSize(blocks.size()),
        leaves(readNumericLeafMeta(directory, field.numValues,
            segmentReadContext(reader.core(), field, field.numberColumn()->location.filenum()))),
        arrayMode((field.flags & FieldType::MULTI_ARRAY) != 0) {
    if (field.endValueRanks()) {
      auto context = segmentReadContext(reader.core(), field, field.endValueRanks().location.filenum());
      endValueRanks = MonoReader(ends, field.docsWithField, context);
      endValueRanks.requireLast(field.numValues, context, "last end-value rank differs from the number of values");
    }
  }

  const DocsReader& docsReader() const noexcept {
    return docs;
  }

  // Returns the end value ranks for a multi-valued column.
  MonoReader* getEndValueRankReader() {
    return endValueRanks ? &endValueRanks : nullptr;
  }

  // Number of values in the field, including repeats in arrays.
  int64_t numValues() const {
    return values.numValues();
  }

  int32_t docsWithField() const {
    return docs.docsWithField();
  }

  bool multiValued() const {
    return endValueRanks.has_value();
  }
  
  int64_t numBlocks() const {
    return values.numBlocks();
  }

  std::span<const char> encodedBlock(int64_t block) const {
    auto info = blockInfo(block);
    auto count = (size_t)valuesInBlock(block);
    size_t bytes = encodedNumericBlockBytes(info, count);
    auto start = info.payloadOffset();
    if (start > payloadSize || bytes > payloadSize - start)
      throw SegmentCorruptError("numeric block exceeds its encoded column");
    // Packed point selection may read the codec tail past the last low bits.
    auto encoded = window ? window->read(start, bytes + LinearPack::TAIL_PAD).first(bytes) : payload.subspan(start, bytes);
    // A block of another kind decodes through what its payload says: its run
    // layout, its exception ranks.
    if (!info.forPacked() && !info.raw() && !NumBlockCodecs::validStructure(info, encoded.data(), count)) {
      throw SegmentCorruptError("invalid numeric block structure");
    }
    return encoded;
  }

  NumColumn readBlock(int64_t index, NumericBlockInfo& info) const {
    info = blockInfo(index);
    auto bytes = encodedBlock(index);
    info.setPayload(0, info.bits(), info.kind());
    static constexpr std::array<char, LinearPack::TAIL_PAD> empty{};
    return NumColumn(bytes.empty() ? empty.data() : bytes.data(), (const char*)&info, valuesInBlock(index));
  }

  class BlockValues {
    IntColReader& source;
    const bool arbitrary;
    int64_t current = -1;
    NumericBlockInfo info{};
    NumColumn block;
    std::optional<NumColumn::Bulk> bulk;
    LUXIR_NOINLINE void loadBlock(int64_t next) {
      block = source.readBlock(next, info);
      if (!arbitrary) bulk.emplace(block);
      current = next;
    }

    LUXIR_INLINE void seekBlock(int64_t next) {
      if (current != next) loadBlock(next);
    }
  public:
    BlockValues(IntColReader& source, bool arbitrary) : source(source), arbitrary(arbitrary) {}
    LUXIR_INLINE int64_t valueAt(int64_t rank) {
      seekBlock(rank / BLOCK_SIZE);
      auto within = rank % BLOCK_SIZE;
      return arbitrary ? block.valueAt(within) : bulk->valueAt(within);
    }
    void read(int64_t first, std::span<int64_t> out) {
      assert(!arbitrary && first >= 0 && first <= source.numValues()
          && out.size() <= (size_t)(source.numValues() - first));
      while (!out.empty()) {
        seekBlock(first / BLOCK_SIZE);
        int64_t within = first % BLOCK_SIZE;
        size_t count = std::min(out.size(), (size_t)(block.numValues() - within));
        bulk->read(within, out.first(count));
        first += (int64_t)count;
        out = out.subspan(count);
      }
    }
  };

  NumericBlockInfo blockInfo(int64_t blockNum) const {
    return values.blockInfo(blockNum);
  }

  std::optional<NumColumnFormat::RankBounds> rankBounds(
      int64_t blockNum, int64_t lo, int64_t hi) const {
    return values.rankBounds(blockNum, lo, hi);
  }

  NumBlockZone blockZone(int64_t blockNum) const {
    return leaves.blockZone(blockNum);
  }

  // Exact per-LEAF_ZONE_SIZE-value bounds, one level under blockZone().
  // Leaf `l` covers value ranks [l * LEAF_ZONE_SIZE,
  // min((l + 1) * LEAF_ZONE_SIZE, numValues)).
  int64_t numLeafZones() const {
    return leaves.numLeafZones();
  }

  const NumColumn& valueColumn() const { return values; }

  // The leaf zones, orders, sketch and optional sums as one copyable view.
  const NumColumnFormat::LeafMeta& leafMeta() const { return leaves; }

  // Whether the leaf zones bound docs' keys: a dense single-valued column,
  // where doc == value rank.
  bool leafBounded() const { return !multiValued() && docsReader().allRows(); }

  int32_t valuesInBlock(int64_t blockNum) const {
    return values.valuesInBlock(blockNum);
  }

  // How well the block zones partition the column's value range, read from
  // the column index alone (block descriptors and zones; no value is read or
  // decoded). Spans are relative to the column span S = max - min, in the
  // stored int64 representation:
  // - meanBlockSpan: mean of span(block) / S. About 1 / blocks when values
  //   arrive sorted, close to 1 when they arrive in random order.
  // - tightBlocks: fraction of blocks with span(block) <= S / 100, the blocks
  //   a short range can skip or take whole.
  // - zoneOverlap: sum of span(block) / S, the expected number of block zones
  //   holding a point of [min, max], so the blocks a point probe cannot skip.
  //   About 1 when sorted whatever the block count, about `blocks` when
  //   random, and under 1 when the values cluster with gaps between them.
  // A column holding one distinct value reports 0, 1 and 0.
  // The block counts are by kind (NumBlockKind): FOR splits into constant
  // (frame of reference, no slope), linear (a fitted slope) and raw (plain
  // int64s); patchedBlocks counts FOR_PATCHED and the ALP kinds, which
  // store a few values apart. bitsPerValue is the encoded payload of every
  // block (dictionaries, run layouts and exceptions included) in bits per
  // value.
  struct ZoneStats {
    int64_t min = 0;
    int64_t max = 0;
    double meanBlockSpan = 0;
    double tightBlocks = 0;
    double zoneOverlap = 0;
    double bitsPerValue = 0;
    int64_t offsetBlocks = 0;
    int64_t linearBlocks = 0;
    int64_t rawBlocks = 0;
    int64_t dictBlocks = 0;
    int64_t runsBlocks = 0;
    int64_t patchedBlocks = 0;
  };

  static ZoneStats zoneStats(const NumColumnFormat::LeafMeta& leaves) {
    ZoneStats stats;
    int64_t count = leaves.numValues();
    int64_t blocks = NumColumnFormat::blockCount(count);
    if (blocks == 0) return stats;
    stats.min = std::numeric_limits<int64_t>::max();
    stats.max = std::numeric_limits<int64_t>::min();
    for (int64_t b = 0; b < blocks; b++) {
      NumBlockZone zone = leaves.blockZone(b);
      stats.min = std::min(stats.min, zone.min);
      stats.max = std::max(stats.max, zone.max);
    }
    double columnSpan = (double)((uint64_t)stats.max - (uint64_t)stats.min);
    double spanSum = 0;
    double bytes = 0;
    int64_t tight = 0;
    for (int64_t b = 0; b < blocks; b++) {
      NumBlockZone zone = leaves.blockZone(b);
      double span = (double)((uint64_t)zone.max - (uint64_t)zone.min);
      double ratio = columnSpan > 0 ? span / columnSpan : 0;
      spanSum += ratio;
      if (ratio <= 0.01) tight++;
      const NumBlockInfo& info = leaves.blockInfo(b);
      size_t inBlock = (size_t)std::min<int64_t>(BLOCK_SIZE, count - b * BLOCK_SIZE);
      size_t encoded = encodedNumericBlockBytes(info, inBlock);
      if (encoded == SIZE_MAX) throw SegmentCorruptError("invalid numeric block descriptor");
      bytes += (double)encoded;
      if (info.raw()) stats.rawBlocks++;
      else if (info.linearFit()) stats.linearBlocks++;
      else if (info.forPacked()) stats.offsetBlocks++;
      else if (info.kind() == NumBlockKind::DICT) stats.dictBlocks++;
      else if (info.kind() == NumBlockKind::RUNS) stats.runsBlocks++;
      else stats.patchedBlocks++;
    }
    stats.meanBlockSpan = spanSum / (double)blocks;
    stats.tightBlocks = (double)tight / (double)blocks;
    stats.zoneOverlap = spanSum;
    stats.bitsPerValue = 8 * bytes / (double)count;
    return stats;
  }

  ZoneStats zoneStats() const { return zoneStats(leaves); }

  // Decode the 128-value codec sub-block containing valueRank without restoring
  // values. The returned slots are directly comparable with query bounds
  // mapped into the block's slot domain (slotBounds), exceptions aside.
  // Returns the global value rank of decoded[0] and writes the number of
  // valid values to count.
  int64_t decodeResidualSubBlock(int64_t valueRank, uint32_t* decoded,
                                 uint32_t& count) const {
    return values.decodeResidualFrame(valueRank, decoded, count);
  }

  // The slot interval of [lo, hi] in a slotComparable block (NumColumn::
  // slotBounds); nullopt when the block's slots are not comparable.
  std::optional<NumColumnFormat::ResidualBounds> slotBounds(
      int64_t blockNum, int64_t lo, int64_t hi) const {
    return values.slotBounds(blockNum, lo, hi);
  }

  // Calls f(valueRank, value) for each exception at value ranks [rank,
  // rank + n), which lie in one block.
  template <class F>
  void forEachException(int64_t rank, uint32_t n, F&& f) const {
    values.forEachException(rank, n, f);
  }

  // Decode reconstructed values for packed predicted/wide or raw blocks.
  int64_t decodeValueSubBlock(int64_t valueRank, int64_t* decoded,
                            uint32_t& count) const {
    if (!window) return values.decodeFrame(valueRank, decoded, count);
    auto index = valueRank / BLOCK_SIZE;
    NumericBlockInfo info;
    auto block = readBlock(index, info);
    return index * BLOCK_SIZE + block.decodeFrame(valueRank % BLOCK_SIZE, decoded, count);
  }

  /// Retrieves the [startValueRank, endValueRank) range for the given doc rank.
  /// only valid if multiValued() is true
  std::pair<int64_t, int64_t> getStartEndValueRank(int32_t docRank) {
    return endValueRanks.valuesAt(docRank);
  }

  /// Retrieves the start value rank for the given doc rank.
  /// only valid if multiValued() is true
  int64_t getStartValueRank(int32_t docRank) const {
    return docRank == 0 ? 0 : endValueRanks.valueAt(docRank - 1);
  }

  bool multiSet() const { return multiValued() && !arrayMode; }

  /// First or last stored value rank. Only valid for multi-valued columns.
  int64_t getEdgeValueRank(int32_t docRank, bool last) {
    return last ? endValueRanks.valueAt(docRank) - 1 : getStartValueRank(docRank);
  }

  // Numeric sort selection in encoded order. Set columns read an edge;
  // arrays scan their source sequence. NaN remains a present encoded value.
  int64_t selectedValue(int32_t docRank, bool maximum, auto& values) {
    assert(multiValued());
    if (multiSet()) return values.valueAt(getEdgeValueRank(docRank, maximum));
    return scanSelectedValue(docRank, maximum, values);
  }

  // Out of line so the array scan does not enlarge the comparators' inlined
  // per-document reads.
  LUXIR_NOINLINE int64_t scanSelectedValue(int32_t docRank, bool maximum, auto& values) {
    auto [start, end] = getStartEndValueRank(docRank);
    return selectedRangeValue(start, end, maximum, values);
  }

  // Select over a contiguous range of value ranks, independent of which
  // documents contributed them. Values remain in their encoded order.
  LUXIR_INLINE int64_t selectedRangeValue(int64_t start, int64_t end, bool maximum, auto& values) {
    assert(start < end);
    int64_t selected = values.valueAt(start);
    for (int64_t rank = start + 1; rank < end; rank++) {
      int64_t next = values.valueAt(rank);
      selected = maximum ? std::max(selected, next) : std::min(selected, next);
    }
    return selected;
  }

  template <class DocAcceptor>
  void pushDocs(DocAcceptor docAcceptor) {
    // TODO OPT: push the acceptor right down into screaming bitset! This avoids switching on the bucket type in the bitset!
    // Make a merging benchmark first though!
  }

  // Decodes one value per call; tuned for scattered / big-skip (sparse) access.
  // Its sibling BulkValues decodes a sub-block at a time for dense iteration.
  // It needs to support more than int32 indexes because of multi-valued fields
  // (i.e. even if you only have 2B docs, a column could have > 4B values).
  class SparseValues {
    const NumColumn& values;
    int64_t index_ = -1;
    int64_t max;
  public:

    SparseValues(const IntColReader& col)
        : values(col.values), max(col.numValues()) {}

    int64_t index() {
      return index_;
    }

    int64_t value() {
      return valueAt(index_);
    }

    int64_t next() {
      if (++index_ >= max) {
        index_ = ENDINDEX;
      }
      return index_;
    }

    // NOTE: rank must be in bounds!
    LUXIR_INLINE int64_t valueAt(int64_t index) {
      return values.valueAt(index);
    }

    int64_t advance(int64_t target) {
      assert (target >= 0 && target < max);
      index_ = target;
      return target;
    }
  };

  /// Decodes sub-blocks at a time when one needs a decent percent of the values.
  class BulkValues {
    NumColumn::Bulk values;
  public:

    BulkValues(const IntColReader& col) : values(col.values) {}

    int64_t index() {
      return values.index();
    }

    int64_t value() {
      return values.value();
    }

    int64_t next() {
      return values.next();
    }

    int64_t advance(int64_t target) {
      return values.advance(target);
    }

    LUXIR_INLINE int64_t valueAt(int64_t index) {
      return values.valueAt(index);
    }

    LUXIR_INLINE std::span<const int64_t> valuesFrom(int64_t index) {
      return values.valuesFrom(index);
    }
  };


  // This is an iterator over documents, so indexes will always be 32 bit.
  template <class ValuesImpl>
  class DocIterator {
  protected:
    const IntColReader& col;
    screaming::BitSet::Iterator docsIter;
    ValuesImpl valueIter;
    int32_t docRank = -1;
    int32_t doc = -1;
    int32_t maxRank;
    bool dense;
  public:

    DocIterator(const IntColReader& col) : col(col), docsIter(col.docs.bitmapIterator()), valueIter(col) {
      maxRank = col.docsWithField();
      dense = col.docs.allRows();
    }

    [[gnu::cold]] void reset() {
      docsIter.reset();
      docRank = doc = -1;
      // Value blocks are keyed by ordinal and remain valid across rewinds.
    }

    ValuesImpl& values() {
      return valueIter;
    }

    int64_t docId() {
      return doc;
    }

    int32_t rank() {
      return docRank;
    }

    // Every document has a value, so a document's rank is its docid and the
    // documents end at rankEnd().
    bool allRows() const {
      return dense;
    }

    int32_t rankEnd() const {
      return maxRank;
    }

    // Scalar access takes the first value at the row's rank. A scalar
    // schema can still read segments written with an array rank map.
    template <bool Ranked>
    LUXIR_INLINE int64_t value() {
      assert(col.multiValued() == Ranked);
      if constexpr (Ranked) return valueIter.valueAt(col.getStartValueRank(docRank));
      else return valueIter.valueAt(docRank);
    }

    LUXIR_INLINE int64_t value() {
      return col.multiValued() ? value<true>() : value<false>();
    }

    // TODO: directly expose docsIter (or the screaming set) here to enable bulk / direct operations on them?

    // Always inlined: the facet and stats column walks call this once per
    // document, and its dense branch is a few instructions. Leaving it to the
    // inliner made it an out-of-line call whenever another caller appeared
    // elsewhere in the translation unit (int facets ran 40-67% slower).
    LUXIR_INLINE int32_t advance(int32_t target) {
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

    // returns the docid corresponding to the next value
    LUXIR_INLINE int32_t next() {
      if (docRank + 1 >= maxRank) {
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

    // Steps to the first later document for which accept(doc, rank) holds,
    // or ENDDOC, as repeated next() calls would. The cursor stays in locals
    // and is stored once on return: a scan that stores it for every document
    // pays a store/reload chain whose cost depended on where the iterator
    // landed in memory (forced column full scans varied by 15%).
    template <typename Accept>
    LUXIR_INLINE int32_t nextWhere(Accept&& accept) {
      int32_t rank = docRank;
      int32_t end = maxRank;
      if (dense) {
        while (++rank < end) {
          if (accept(rank, rank)) {
            docRank = rank;
            return doc = rank;
          }
        }
      } else {
        while (++rank < end) {
          int32_t next = docsIter.next();
          if (accept(next, rank)) {
            docRank = rank;
            return doc = next;
          }
        }
      }
      docRank = rank - 1;
      return doc = ENDDOC;
    }
  };

  using SparseIterator = DocIterator<SparseValues>;  // decodes individual values (good for big skipping)
  using BulkIterator = DocIterator<BulkValues>;  // decodes blocks of values (good for iterating or small skipping)
  using Iterator = BulkIterator;

  /// docids is a sorted range of docids to load values for in a multi-valued field.
  /// calls
  ///    callback(size_t input_index, int32_t docid, int64_t value, int64_t value_index, int64_t numValues)
  /// for each docid that has any values.
  /// For example, if docids[4]==1000, and docid 1000 has values {10, 11, 12}, then the callbacks would be:
  /// callback(4, 1000, 10, 0, 3), callback(4, 1000, 11, 1, 3), callback(4, 1000, 12, 2, 3).
  static void getValues(MemPool& pool, PostingsReader& postingsReader,
                        const DecodedFieldRecord& fieldInfo, std::ranges::input_range auto&& sortedIds, auto&& callback) {
    IntColReader intColReader(postingsReader, fieldInfo);
    intColReader.projectValues(sortedIds, callback);
  }

  void projectValues(std::ranges::input_range auto&& sortedIds, auto&& callback) {
    IntColReader::Iterator iter(*this);

    int32_t foundid = -1;
    size_t idx = 0;
    for (int32_t docid : sortedIds) {
      if (foundid < docid) {
        foundid = iter.advance(docid);
      }
      if (foundid == docid) {
        if (!multiValued()) {
          auto val = iter.value<false>();
          callback(idx, docid, val, 0, 1);
        } else {
          auto [start, end] = getStartEndValueRank(iter.rank());
          auto n = end - start;
          for (int64_t vrank = 0; vrank < n; vrank++) {
            auto val = iter.values().valueAt(start + vrank);
            callback(idx, docid, val, vrank, n);
          }
        }
      } else if (foundid == IntColReader::ENDDOC) {
        break;
      }
      idx++;
    }
  }

  // Project sorted doc IDs from dense views whose selected blocks were validated.
  static void projectDense(ReadView payload, ReadView descriptors, int32_t count,
                           std::ranges::input_range auto&& docs, auto&& write) {
    NumColumn column(payload.data(), descriptors.data(), count);
    NumColumn::Bulk values(column);
    size_t row = 0;
    for (int32_t doc : docs) write(row++, doc, values.valueAt(doc));
  }

  /// docids is a sorted range of docids to load values for in a multi-valued field.
  /// calls callback(size_t input_index, int32_t docid, int64_t value) for each docid that has any values.
  static void getSingleValues(MemPool& pool, PostingsReader& postingsReader,
                        const DecodedFieldRecord& fieldInfo, std::ranges::input_range auto&& sortedDocIds, auto&& callback) {
    IntColReader intColReader(postingsReader, fieldInfo);
    auto project = [&]<bool Ranked>() {
      IntColReader::Iterator iter(intColReader);
      int32_t foundid = -1;
      size_t idx = 0;
      for (int32_t docid : sortedDocIds) {
        if (foundid < docid) foundid = iter.advance(docid);
        if (foundid == docid) callback(idx, docid, iter.value<Ranked>());
        else if (foundid == IntColReader::ENDDOC) break;
        idx++;
      }
    };
    if (intColReader.multiValued()) project.template operator()<true>();
    else project.template operator()<false>();
  }


};


} // end namespace
