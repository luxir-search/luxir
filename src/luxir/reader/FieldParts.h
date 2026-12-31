// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include "luxir/codec/LinearPack.h"
#include "luxir/schema/FieldType.h"
#include "luxir/store/OutputStream.h"
#include "Postings.h"
#include "FieldStats.h"

// A field record locates the data for one field and carries the layout numbers
// needed to open it. Writers supply these descriptors and readers use them to
// open the data.
namespace luxir::field_parts {

// Zero marks an absent file. File 0's data ends at the catalog.
using FileSizes = std::span<const uint64_t>;

// A byte range in one of the segment's files: everything needed to map or
// range-read one piece of data.
struct Slice {
  seg_location location;  // File number and offset of the first byte.
  uint64_t bytes = 0;     // Length of the slice.

  // A present slice may have zero bytes. Only a null location with zero
  // bytes is absent, so file 0's header (bytes at offset 0) is present.
  bool has_value() const noexcept { return bytes != 0 || !location.isNull(); }
  explicit operator bool() const noexcept { return has_value(); }

  seg_location end() const { return location.addOffset(bytes); }

  Slice subSlice(uint64_t offset, uint64_t length) const {
    if (offset > bytes || length > bytes - offset) {
      throw std::out_of_range("slice outside stream");
    }
    return {location.addOffset(offset), length};
  }

  bool operator==(const Slice&) const = default;
};

// Byte length of the monotonic payload before its block metadata, if the slice fits.
std::optional<uint64_t> monotonicBlocksBytes(Slice slice, int64_t numValues) noexcept;

// Consecutive term blocks with common docs and positions streams.
struct TermRun {
  int32_t firstTermOrd;      // Ordinal within the field of this run's first term.
  int32_t firstBlockOrd;     // Ordinal within the field of this run's first dictionary block.
  Slice docs;                // Doc IDs and frequencies, null for an empty stream.
  Slice positions;           // Positions, null for an empty stream.

  int32_t blockForTerm(int64_t termOrd) const noexcept {
    return (int32_t)(firstBlockOrd + (termOrd - firstTermOrd) / Postings::TERMS_BLOCK_SIZE);
  }

  int64_t firstTermForBlock(int32_t blockOrd) const noexcept {
    return firstTermOrd + (int64_t)(blockOrd - firstBlockOrd) * Postings::TERMS_BLOCK_SIZE;
  }

  bool operator==(const TermRun&) const = default;
};

// Dictionary blocks, packed field-relative starts, padded trie and optional guide.
struct Terms {
  seg_location location;          // First dictionary block.
  uint64_t dictionaryBytes = 0;   // Byte length of the dictionary blocks.
  uint64_t trieBytes = 0;         // Trie extent including decoder slack.
  uint64_t trieRootOffset = 0;    // Root offset relative to the start of the trie.
  std::span<const TermRun> runs;  // Run starts in term order.
  uint32_t guideBytes = 0;        // Unaligned directory for cold exact lookups.
  mutable uint32_t guidedBytes = 0;  // Not stored: dictionary bytes that lookups chose through the directory.

  Slice dictionaryBlocks() const { return {location, dictionaryBytes}; }

  static constexpr uint8_t blockOffsetWidth(uint64_t bytes, uint32_t blocks) noexcept {
    static_assert(std::bit_width(seg_location::maxOffset()) <= LinearPack::MAX_BITS);
    assert(blocks && bytes);
    return blocks == 1 ? 0 : (uint8_t) std::bit_width(bytes - 1);
  }

  Slice blockOffsets(int32_t blocks) const {
    auto width = blockOffsetWidth(dictionaryBytes, blocks);
    return {dictionaryBlocks().end(), LinearPack::packedByteSize(blocks, width)};
  }

  Slice guide(Slice trie) const { return {trie.end(), guideBytes}; }

  bool operator==(const Terms& other) const {
    return location == other.location && dictionaryBytes == other.dictionaryBytes && trieBytes == other.trieBytes
        && trieRootOffset == other.trieRootOffset && guideBytes == other.guideBytes
        && std::ranges::equal(runs, other.runs);
  }
};

// Dictionary layout derived from the last run and the indexed term count.
int32_t termBlockCount(const Terms& terms, int64_t numTerms) noexcept;
Slice termTrie(Slice offsets, uint64_t trieBytes);

// Column of int64 values (integers, sortable float bits, dates, geo and interval
// encodings), opened by IntColReader.
struct NumberColumn {
  seg_location location;     // Value blocks, alignment padding, then the index.
  uint64_t blocksBytes = 0;  // Encoded payload, excluding padding.
  uint64_t indexBytes = 0;   // Block metadata, zones and leaf statistics.

  Slice blocks() const { return {location, blocksBytes}; }
  Slice index() const;
  bool operator==(const NumberColumn&) const = default;
};

// Exclusive TEXT value ends. The record header keeps the dictionary bounds.
struct ValueEnds {
  static constexpr int64_t UNKNOWN = -1;
  NumberColumn number;
  ScalarBounds bounds;
  bool operator==(const ValueEnds&) const = default;
};

// Says which pairs of words the pair field of a text field holds: all whose words are both covered.
struct CommonGrams {
  static constexpr size_t MAX_WORD_BYTES = 127;
  int64_t minTtf = 1;  // Coverage uses this segment's raw parent dictionary frequencies.
  uint32_t numWords = 0;

  static bool eligible(std::string_view word) {
    return !word.empty() && word.size() <= MAX_WORD_BYTES && !word.contains(' ');
  }

  static PackedTerm key(char* bytes, std::string_view first, std::string_view second) {
    assert(eligible(first) && eligible(second));
    bytes[0] = (char)(1 + first.size() + second.size());
    std::ranges::copy(first, bytes + 1);
    bytes[1 + first.size()] = ' ';
    std::ranges::copy(second, bytes + 2 + first.size());
    return PackedTerm(bytes);
  }

  static bool covers(const CommonGrams* part, int64_t ttf, std::string_view word) {
    return part && ttf >= part->minTtf && eligible(word);
  }
};

// A frequent term's zero-based ordinal and raw document frequency.
struct FrequentTerm {
  uint32_t ordinal;
  uint32_t df;
  bool operator==(const FrequentTerm&) const = default;
};

inline constexpr int32_t frequentTermLocalCutoff(int32_t docs) noexcept {
  return docs / 100 + 1;
}

// DIRECT packs each ordinal less the column's minOrdinal at a fixed width, so
// a column that never stores zero packs ordinals 1..numTerms in
// bit_width(numTerms - 1) bits. PREDICTED packs residuals against a
// line fitted to each block of 4096 values. The fit is in the block metadata.
// RUNS stores each such block as maximal runs of one ordinal (BlockRuns), each
// run's ordinal less the block's lowest. The block metadata is in the same
// form (OrdColumnFormat::PredictedBlockInfo).
enum class OrdMode : uint8_t { DIRECT, PREDICTED, RUNS, LAST = RUNS };
// DOC_ID stores one entry per doc ID and uses zero for missing values.
// RANK stores one entry per value, addressed through the doc rank.
enum class OrdIndexing : uint8_t { DOC_ID, RANK, LAST = RANK };

// Column of term ordinals for a field that also has a term dictionary, opened by
// OrdColReader.
struct OrdColumn {
  seg_location location;                       // Packed values followed immediately by block metadata.
  uint64_t valuesBytes = 0;                    // Packed payload length, derived for DIRECT.
  OrdMode mode = OrdMode::DIRECT;              // Packing mode.
  OrdIndexing indexing = OrdIndexing::DOC_ID;  // Whether entries follow doc IDs or value ranks.

  // Ordinals may be addressed by doc ID or by value rank.
  static uint64_t encodedCount(OrdIndexing indexing, int32_t maxDoc, int64_t numValues) noexcept {
    return indexing == OrdIndexing::DOC_ID ? maxDoc : numValues;
  }
  // The lowest ordinal an entry holds: zero, a missing doc, only in a sparse
  // DOC_ID column, and one otherwise.
  static uint32_t minOrdinal(OrdIndexing indexing, bool dense) noexcept {
    return dense || indexing == OrdIndexing::RANK;
  }
  Slice values() const { return {location, valuesBytes}; }
  bool operator==(const OrdColumn&) const = default;
};

// Null for a direct ord column, which has no metadata.
Slice ordBlockMetadata(const OrdColumn& column, uint64_t count);

// Column of concatenated byte strings, opened by StrColReader and VectorReader.
// A plain column stores every value in rank order. A dictionary column stores
// its distinct values once, sorted, and the entry ordinal of each value rank
// as an ord column, as an indexed string column stores its term ordinals.
struct BytesColumn {
  Slice values;      // Plain: all values in rank order. Dictionary: the sorted entries.
  Slice endOffsets;  // Monotonic end byte offsets of `values`, null for fixed stride.
  uint8_t vectorEncoding = 0;  // VECTOR only: the values' VectorEncoding, as written for this segment.
  // VECTOR only, never BIT: every value was a unit vector when it was written
  // (see VectorReader::writtenUnit).
  bool vectorWrittenUnit = false;
  // Dictionary only: 1 + the entry ordinal of each value rank, so ordinals
  // follow the ord column's convention (0 reserved, `entries` the highest).
  // PREDICTED and indexed by value rank.
  OrdColumn ords{};
  uint64_t entries = 0;     // Dictionary entries, 0 for a plain column.
  uint64_t valueBytes = 0;  // Dictionary only: the bytes of all values, as a plain column holds them.

  bool dictionary() const noexcept { return entries != 0; }
  // Number of byte strings in `values`.
  int64_t storedStrings(int64_t numValues) const noexcept { return entries ? (int64_t)entries : numValues; }
  // The packed ordinals of a dictionary column, without their descriptors
  // (ordBlockMetadata). Null for a plain column.
  Slice ordValues() const { return entries ? ords.values() : Slice{}; }
  // Bytes of all values as a plain column holds them.
  uint64_t plainBytes() const noexcept { return entries ? valueBytes : values.bytes; }
  bool operator==(const BytesColumn&) const = default;
};

// Null for a plain column.
Slice ordBlockMetadata(const BytesColumn& column, int64_t numValues);

// Fixed stride in bytes of the stored strings, or -1 for variable offsets or
// an invalid fixed size.
int32_t bytesStride(const BytesColumn& column, int64_t numValues) noexcept;

// The kinds of column. A field has at most one column.
enum class ColumnKind : uint8_t { NONE, NUMBER, ORD, BYTES, VALUE_ENDS };

// The kind of column a field of this type and flags has, when it has one.
inline ColumnKind columnKind(FieldType::Type type, FieldType::flag_type flags) noexcept {
  switch (FieldType::storage(type)) {
    case FieldType::Storage::TEXT:
      return type == FieldType::TEXT && FieldType::hasPositions(flags) && !(flags & FieldType::COLUMN_STORED)
          ? ColumnKind::VALUE_ENDS : ColumnKind::NONE;
    case FieldType::Storage::INT64: return ColumnKind::NUMBER;
    case FieldType::Storage::TERMS: return (flags & FieldType::INDEX_DOCS) ? ColumnKind::ORD : ColumnKind::BYTES;
    case FieldType::Storage::VECTOR: return ColumnKind::BYTES;
    default: return ColumnKind::NONE;
  }
}

// BKD tree over the field's values (numeric range, geo, interval), opened by
// PointsReader and BKDReader.
struct Points {
  seg_location location;          // Point leaves followed immediately by the directory.
  uint64_t leavesBytes = 0;       // Encoded (value, doc) leaf blocks.
  uint16_t maxPointsPerLeaf = 0;  // Leaf capacity, used to derive the directory length.

  Slice leaves() const { return {location, leavesBytes}; }
  bool operator==(const Points&) const = default;
};

// Each interval contributes one point for its two endpoint values.
uint64_t pointCount(FieldType::Type type, int64_t numValues) noexcept;
uint64_t pointLeafCount(const Points& points, FieldType::Type type, int64_t numValues) noexcept;
Slice pointsDirectory(const Points& points, FieldType::Type type, int64_t numValues);

// FLAT stores a byte per doc ID. SPARSE stores a byte per doc with the field in
// rank order. CONSTANT stores the one byte every doc with the field has. PACKED
// stores bit-packed codes (see NormsLayout) in packedBytes.
enum class NormsMode : uint8_t { FLAT, SPARSE, CONSTANT, PACKED, LAST = PACKED };

// Length norms of a text field: a norm byte per document, stored in the layout
// the mode selects.
struct Norms {
  seg_location location;             // Norm bytes in the layout the mode selects.
  NormsMode mode = NormsMode::FLAT;  // Layout of the bytes at location.
  uint64_t packedBytes = 0;          // Region size of a PACKED layout, 0 otherwise.

  static uint64_t bytes(NormsMode mode, int32_t maxDoc, int32_t docsWithField,
                        uint64_t packedBytes) noexcept {
    switch (mode) {
      case NormsMode::FLAT: return (uint64_t)maxDoc;
      case NormsMode::SPARSE: return (uint64_t)docsWithField;
      case NormsMode::CONSTANT: return 1;
      case NormsMode::PACKED: return packedBytes;
    }
    return 0;
  }
  bool operator==(const Norms&) const = default;
};

// Extent of the norm bytes in the selected layout.
inline Slice normsValues(const Norms& norms, int32_t maxDoc, int32_t docsWithField) {
  return {norms.location, Norms::bytes(norms.mode, maxDoc, docsWithField, norms.packedBytes)};
}

// A stored-fields resource: the retrievable values of every field assigned to it,
// compressed in chunks of consecutive documents. One record per resource per row
// space, not one per stored field. Opened by StoredFieldsReader.
struct Stored {
  int32_t numChunks = 0;         // Number of entries in firstDocs.
  int32_t numDirtyChunks = 0;    // Chunks sealed before reaching a chunk limit.
  int64_t maxChunkBytes = 0;     // Largest uncompressed chunk, for sizing scratch.
  // Compression codec for chunks.
  StoredChunkFormat::Codec codec = StoredChunkFormat::Codec::LZ4;
  bool sourceBacked = false;     // Names are followed by the source-backed field ids.
  uint32_t chunkTarget = 0;      // Uncompressed bytes at which a chunk is sealed.
  uint32_t maxDocsPerChunk = 0;  // Doc limit for one compressed chunk.
  seg_location location;         // Chunks, optional dictionary, then names.
  int64_t chunksBytes = 0;       // Compressed chunks, back to back.
  uint64_t dictionaryBytes = 0;  // Zero when no dictionary was trained.
  uint64_t namesBytes = 0;       // Member count followed by packed field names.
  Slice firstDocs;               // Monotonic first doc per chunk (numChunks values).
  Slice chunkOffsets;            // Monotonic chunk offsets ending at chunksBytes (numChunks + 1 values).

  // Persisted chunk layout. Compression level and training policy are schema settings.
  StoredChunkFormat format() const {
    return {.codec = codec, .chunkTarget = chunkTarget, .maxDocsPerChunk = maxDocsPerChunk, .dictionaryBytes = 0};
  }
  Slice chunks() const { return {location, (uint64_t)chunksBytes}; }
  Slice dictionary() const {
    return dictionaryBytes ? Slice{location.addOffset(chunksBytes), dictionaryBytes} : Slice{};
  }
  Slice names() const { return {location.addOffset(chunksBytes).addOffset(dictionaryBytes), namesBytes}; }
  bool operator==(const Stored&) const = default;
};

} // namespace luxir::field_parts
