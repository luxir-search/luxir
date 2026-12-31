// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <vector>
#include <span>
#include <stdexcept>
#include "StrColReader.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/ShortReadScope.h"
#include "luxir/util/ApiError.h"
#include "luxir/codec/VectorCodec.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/screaming.h"

namespace luxir {

/// Thin wrapper around StrColReader that interprets the column's fixed-size
/// byte blobs as vectors in the segment's VectorEncoding (recorded on the
/// column descriptor, not taken from the schema).  Dimensions are derived from
/// the column's fixedValueSize and the encoding; the schema does not need to
/// declare dims.  writtenUnit() is likewise the segment's own record of
/// whether its values were written as unit vectors: the schema only says what
/// new segments get.
///
/// rowAtRank(r) returns the r-th stored value in its encoding (score it with a
/// VectorScorer), decodeAtRank(r) materializes it as floats.  For multi-valued
/// fields, valueRange(docRank) gives [startValueRank, endValueRank).
class VectorReader {
  StrColReader column;
  VectorEncoding vectorEncoding;
  bool unitWhenWritten;
  int32_t dimensions;
  // Deferred columns only. `bound` holds rows the caller pinned in its own
  // scope (see bind()), sorted by file offset and disjoint. A read outside them
  // pins its row in `singles`, which is replaced every SINGLE_PINS rows so a
  // sparse walk keeps a bounded set pinned. A reader belongs to one thread, so
  // this needs no lock.
  mutable std::vector<std::pair<uint64_t, ReadView>> bound;  // file offset, pinned bytes
  mutable std::unique_ptr<ShortReadScope> singles;
  mutable uint32_t singlePins = 0;
  static constexpr uint32_t SINGLE_PINS = 256;

  // Deferred columns: the row inside the views bound, or nullptr.
  const char* boundRow(int64_t valueRank) const {
    uint64_t offset = rowOffset(valueRank), length = (uint64_t)valueBytes();
    auto it = std::upper_bound(bound.begin(), bound.end(), offset,
        [](uint64_t value, const auto& entry) { return value < entry.first; });
    if (it == bound.begin()) return nullptr;
    auto& [start, view] = *std::prev(it);
    return offset + length <= start + view.size() ? view.data() + (offset - start) : nullptr;
  }

  const char* pinnedRow(int64_t valueRank) const {
    if (const char* row = boundRow(valueRank)) return row;
    // Not pinned ahead: one blocking range read.
    if (!singles || ++singlePins >= SINGLE_PINS) resetSingles();
    try {
      return singles->scope().pin(rowRange(valueRank, valueRank + 1)).data();
    } catch (const ResourceExhaustedError& e) {
      // The request's pin limit: give back the rows kept so far.
      if (e.code != "request_pin_limit_exceeded" || singlePins == 0) throw;
      resetSingles();
      return singles->scope().pin(rowRange(valueRank, valueRank + 1)).data();
    }
  }

  void resetSingles() const {
    singles.reset();
    singles = std::make_unique<ShortReadScope>();
    singlePins = 0;
  }

  uint64_t rowOffset(int64_t valueRank) const {
    return (uint64_t)column.valuesOffset() + (uint64_t)valueRank * (uint64_t)valueBytes();
  }

public:
  /// WHOLE pins the column's value bytes at open. DEFERRED leaves them on a
  /// cached image (storage that fills by range, such as an object store),
  /// where pinning them would fill the whole column: planning, filter folds
  /// and rank-live bitmaps read only the has-field bitset and the mono
  /// columns, and vectors are read through the rows and windows the caller
  /// pins (bind()). On a direct image (RAM, a mapping) the values are mapped
  /// either way and deferred() is false.
  enum class Values { WHOLE, DEFERRED };

  /// The encoding recorded on a vector field's column descriptor.
  static VectorEncoding encodingOf(const DecodedFieldRecord& fieldInfo) {
    const auto* bytes = fieldInfo.bytesColumn();
    return (VectorEncoding)(bytes ? bytes->vectorEncoding : 0);
  }

  /// writtenUnit() and unitLength() from a vector field's column descriptor.
  static bool writtenUnitOf(const DecodedFieldRecord& fieldInfo) {
    const auto* bytes = fieldInfo.bytesColumn();
    return bytes && bytes->vectorWrittenUnit;
  }
  static bool unitLengthOf(const DecodedFieldRecord& fieldInfo) {
    return writtenUnitOf(fieldInfo) && vcodec::keepsUnitLength(encodingOf(fieldInfo));
  }

  VectorReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo, Values values = Values::WHOLE)
    : column(reader, fieldInfo, nullptr, values == Values::DEFERRED),
      vectorEncoding(encodingOf(fieldInfo)),
      unitWhenWritten(writtenUnitOf(fieldInfo)),
      dimensions(0) {
    dimensions = dimensionsOf(fieldInfo, column.fixedValueSize());
  }
  static int32_t dimensionsOf(const DecodedFieldRecord& fieldInfo, int32_t stride) {
    auto vectorEncoding = encodingOf(fieldInfo);
    if (!vcodec::valid((int32_t)vectorEncoding) || stride < 0) {
      throw std::runtime_error(std::format(
        "vector field '{}' has an unsupported column layout (encoding {})",
        (std::string_view)fieldInfo.name, (int32_t)vectorEncoding));
    }
    auto dimensions = vcodec::dimsFromBytes(vectorEncoding, stride);
    if (dimensions < 0) {
      throw std::runtime_error(std::format(
        "vector field '{}' value size {} is invalid for encoding {}",
        (std::string_view)fieldInfo.name, stride, vcodec::name(vectorEncoding)));
    }
    return dimensions;
  }

  int32_t dims() const { return dimensions; }

  VectorEncoding encoding() const { return vectorEncoding; }

  /// Every value was a unit vector before it was encoded: normalized on write,
  /// or asserted unit by the caller.  A merge that re-encodes such a value
  /// restores its length first.  False when not known, as after a merge with
  /// values that were not.
  bool writtenUnit() const { return unitWhenWritten; }

  /// Every stored value is unit length, so cosine over this column is a dot
  /// product and nothing divides by |x|.  Narrower than writtenUnit(): f16 and
  /// bf16 rounding changes the length (vcodec::keepsUnitLength).
  bool unitLength() const { return unitWhenWritten && vcodec::keepsUnitLength(vectorEncoding); }

  /// Stored bytes per vector.
  int32_t valueBytes() const { return column.fixedValueSize(); }

  int32_t docsWithField() const { return column.docsWithField(); }

  /// True when the value bytes are pinned by range (see Values).
  bool deferred() const { return column.deferredValues(); }

  /// The file holding the values.
  InputFile* file() const { return column.valuesFile(); }
  /// Deferred columns: the bytes of vectors [from, to) as a range to pin or advise.
  ReadRange rowRange(int64_t from, int64_t to) const {
    auto stride = (uint64_t)valueBytes();
    return column.valuesPart().subrange((uint64_t)from * stride, (uint64_t)(to - from) * stride);
  }

  /// Deferred columns: the vectors [from, to) a pin of valueRank's row holds
  /// whole in the cache's chunks, slack included: pinning them all fills and
  /// charges no more. Only valueRank when the chunks are not known.
  std::pair<int64_t, int64_t> rowsPinnedWith(int64_t valueRank) const {
    auto held = ReadScopeAccess::protectedRange(rowRange(valueRank, valueRank + 1));
    if (!held || held->chunks == 0) return {valueRank, valueRank + 1};
    auto stride = (uint64_t)valueBytes(), start = (uint64_t)column.valuesOffset();
    uint64_t past = held->past - kReadViewSlack;
    int64_t from = held->first <= start ? 0 : (int64_t)((held->first - start + stride - 1) / stride);
    int64_t to = past <= start ? 0 : (int64_t)((past - start) / stride);
    // The slack ends with the file, so the file's last row can lack it.
    return {std::min(from, valueRank), std::max(std::min(to, numVectors()), valueRank + 1)};
  }

  /// The values part a DEFERRED reader of this field leaves unpinned (its
  /// values are on a cached image), or nullopt when the reader would map them.
  /// Opens nothing, so a caller can plan its reads before it opens readers.
  static std::optional<ReadPart> deferredValues(PostingsReader& reader, const DecodedFieldRecord& fieldInfo) {
    const auto* bytes = fieldInfo.bytesColumn();
    if (!bytes || fieldInfo.bytesStride() <= 0 || !reader.core().isCached(bytes->values)) return std::nullopt;
    return reader.core().part(bytes->values, PartKind::VECTORS);
  }

  /// Deferred columns: reads of the rows inside `views` (file offset, bytes)
  /// make no request. The caller pinned them, typically in a ReadRound shared
  /// with other readers, and keeps them pinned until this reader's last read of
  /// them. Replaces the views bound before; `views` must be disjoint. A read
  /// outside them pins its row on its own (one blocking read).
  ///
  /// A view returned by rowAtRank() or vectorAtRank() of a deferred column is
  /// valid only until the next read of this reader or the next bind(): use it
  /// at once.
  void bind(std::vector<std::pair<uint64_t, ReadView>> views) {
    std::sort(views.begin(), views.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    bound = std::move(views);
  }

  int64_t numVectors() const { return column.numValues(); }

  /// Some document of this segment holds several vectors. A column declared
  /// multi keeps its end-value ranks and its reverse map even when no document
  /// does. Every document with the field has at least one vector, so equal
  /// counts mean exactly one each: value rank equals doc rank, and the segment
  /// reads as single-valued. Holds per segment, never for the field.
  bool multiValued() const { return column.multiValued() && numVectors() != docsWithField(); }

  /// Stored value (in this segment's encoding) at a global value rank
  /// (0..numVectors()-1).
  std::string_view rowAtRank(int64_t valueRank) const {
    if (deferred()) return {pinnedRow(valueRank), (size_t)valueBytes()};
    return column.valueAt(valueRank);
  }

  /// Asks the CPU to load the first `maxBytes` of the row at a global value
  /// rank into cache, ahead of its rowAtRank(). Makes no read and never
  /// blocks: a deferred column's row outside the views bound is left to the
  /// read that needs it, and a mapped row that is not resident is not faulted
  /// in (the OS read-ahead, see RowReadAhead, covers cold rows).
  LUXIR_INLINE void prefetchRow(int64_t valueRank, int32_t maxBytes) const {
    const char* row = deferred() ? boundRow(valueRank) : column.valueAt(valueRank).data();
    int32_t bytes = std::min(valueBytes(), maxBytes);
    if (!row || bytes <= 0) return;
    const char* last = row + bytes - 1;
    for (const char* p = row; p < last; p += 64) __builtin_prefetch(p);
    __builtin_prefetch(last);
  }

  /// Decodes the vector at a global value rank into out[0..dims()).
  void decodeAtRank(int64_t valueRank, float* out) const {
    vcodec::decode(vectorEncoding, rowAtRank(valueRank).data(), dimensions, out);
  }

  /// Decodes n consecutive vectors starting at valueRank into out (n * dims()).
  void decodeRange(int64_t valueRank, int64_t n, float* out) const {
    if (n <= 0) return;
    assert(!deferred());  // reads consecutive rows through one view
    const char* base = rowAtRank(valueRank).data();
    int64_t stride = valueBytes();
    if (vectorEncoding == VectorEncoding::F32) {
      std::memcpy(out, base, (size_t)(n * stride));
      return;
    }
    for (int64_t i = 0; i < n; i++) {
      vcodec::decode(vectorEncoding, base + i * stride, dimensions, out + i * dimensions);
    }
  }

  /// F32 columns only: the vector at a global value rank, without a copy.
  /// Other encodings must go through rowAtRank or decodeAtRank; reading their
  /// bytes as floats would return garbage, so this is checked in every build.
  LUXIR_INLINE std::span<const float> vectorAtRank(int64_t valueRank) const {
    if (vectorEncoding != VectorEncoding::F32) [[unlikely]] notF32();
    auto bytes = rowAtRank(valueRank);
    return std::span<const float>((const float*)bytes.data(), (size_t)dimensions);
  }

  /// F32 columns only, single-valued: the vector for the doc at a doc rank.
  std::span<const float> singleVectorAt(int32_t docRank) const {
    assert(!multiValued());
    return vectorAtRank((int64_t)docRank);
  }

  /// Multi-valued accessor: [startValueRank, endValueRank) of the given doc rank.
  std::pair<int64_t, int64_t> valueRange(int32_t docRank) const {
    assert(multiValued());
    return column.getStartEndValueRank(docRank);
  }

  /// Whether this segment carries the per-vector-rank -> docId reverse map.
  /// Segments that are not multiValued() use the identity map or the docs
  /// bitmap, whether or not their column carries one.
  bool hasOwners() { return column.ownerIndex() != nullptr; }

  /// Multi-valued: map a global vector rank (0..numVectors()-1) to the segment-local
  /// docId that owns it.  Requires hasOwners().
  int32_t docForVectorRank(int64_t valueRank) {
    MonoReader* index = column.ownerIndex();
    assert(index != nullptr);
    return (int32_t)index->valueAt(valueRank);
  }

  StrColReader& strColReader() { return column; }

  using Iterator = StrColReader::DocIterator;

private:
  [[noreturn]] void notF32() const {
    throw std::logic_error(std::format(
      "f32 vector accessor used on a {} column", vcodec::name(vectorEncoding)));
  }
};

/// Build a pool-backed valueRank -> docId resolver for a sparse single-valued vector
/// column: docId is the valueRank-th set bit of the column's has-field bitset
/// (screaming::BitSet::Selector::select).  The Selector and its prefix are allocated in
/// `pool`, so the result outlives the (scratch) VectorReader the bitset came from; the
/// bitset's underlying data and `pool` must outlive the returned Selector.
inline screaming::BitSet::Selector* makeValueDocSelector(MemPool& pool,
                                                         const screaming::BitSet& bitset) {
  return pool.make<screaming::BitSet::Selector>(
      bitset, pool.make_span<int32_t>((size_t)bitset.nBuckets + 1));
}

} // namespace luxir
