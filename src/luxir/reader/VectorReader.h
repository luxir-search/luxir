// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstring>
#include <format>
#include <memory>
#include <vector>
#include <span>
#include <stdexcept>
#include "StrColReader.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadRound.h"
#include "luxir/codec/VectorCodec.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/screaming.h"

namespace luxir {

/// Thin wrapper around StrColReader that interprets the column's fixed-size
/// byte blobs as vectors in the segment's VectorEncoding (recorded on the
/// column descriptor, not taken from the schema).  Dimensions are derived from
/// the column's fixedValueSize and the encoding; the schema does not need to
/// declare dims.
///
/// rowAtRank(r) returns the r-th stored value in its encoding (score it with a
/// VectorScorer), decodeAtRank(r) materializes it as floats.  For multi-valued
/// fields, valueRange(docRank) gives [startValueRank, endValueRank).
class VectorReader {
  StrColReader column;
  VectorEncoding vectorEncoding;
  int32_t dimensions;
  // Deferred columns only. A batch pins its ranges in one operation scope and
  // releases them all when the scope goes; `batches` is sorted by file offset
  // and its ranges are disjoint. A read that no batch covers pins its row in
  // `singles`, which is replaced every SINGLE_PINS rows so a sparse walk keeps
  // a bounded set pinned. A reader belongs to one thread, so this needs no lock.
  struct Batch {
    std::unique_ptr<OperationReadScope> pins;
    std::vector<std::pair<uint64_t, ReadView>> views;  // file offset, pinned bytes
  };
  mutable std::vector<Batch> batches;
  mutable std::unique_ptr<OperationReadScope> singles;
  mutable uint32_t singlePins = 0;
  static constexpr uint32_t SINGLE_PINS = 256;

  const char* pinnedRow(int64_t valueRank) const {
    uint64_t offset = rowOffset(valueRank), length = (uint64_t)valueBytes();
    for (size_t b = 0; b < batches.size(); b++) {
      auto& views = batches[b].views;
      auto it = std::upper_bound(views.begin(), views.end(), offset,
          [](uint64_t value, const auto& entry) { return value < entry.first; });
      if (it == views.begin()) continue;
      auto& [start, view] = *std::prev(it);
      if (offset + length > start + view.size()) continue;
      const char* row = view.data() + (offset - start);
      // Reads move forward: release the batches behind this one.
      if (b > 0) batches.erase(batches.begin(), batches.begin() + (ptrdiff_t)b);
      return row;
    }
    // Not pinned ahead: one blocking range read, kept apart from the batches.
    if (!singles || ++singlePins >= SINGLE_PINS) {
      singles.reset();
      singles = std::make_unique<OperationReadScope>();
      singlePins = 0;
    }
    return singles->scope.pin(rowRange(valueRank, valueRank + 1)).data();
  }

  uint64_t rowOffset(int64_t valueRank) const {
    return (uint64_t)column.valuesOffset() + (uint64_t)valueRank * (uint64_t)valueBytes();
  }

public:
  /// WHOLE pins the column's value bytes at open. DEFERRED leaves them on a
  /// cached image (storage that fills by range, such as an object store),
  /// where pinning them would fill the whole column: planning, filter folds
  /// and rank-live bitmaps read only the has-field bitset and the mono
  /// columns, and vectors are read through pin() batches and the windows the
  /// caller pins. On a direct image (RAM, a mapping) the values are mapped
  /// either way and deferred() is false.
  enum class Values { WHOLE, DEFERRED };

  /// The encoding recorded on a vector field's column descriptor.
  static VectorEncoding encodingOf(const DecodedFieldRecord& fieldInfo) {
    const auto* bytes = fieldInfo.bytesColumn();
    return (VectorEncoding)(bytes ? bytes->vectorEncoding : 0);
  }

  VectorReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo, Values values = Values::WHOLE)
    : column(reader, fieldInfo, nullptr, values == Values::DEFERRED),
      vectorEncoding(encodingOf(fieldInfo)),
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

  /// Deferred columns: pins the ranges together (one ReadRound, so the cache
  /// merges their fills and the source sees them at once) and keeps the pins,
  /// so reads of the vectors in them make no request. The ranges must not
  /// overlap each other or ranges pinned before. A batch is
  /// released once a read moves past it (ascending ranks), so a walk that
  /// pins batches ahead of its reads keeps the unread ones; a read outside
  /// every batch falls back to a single blocking pin.
  ///
  /// A view returned by rowAtRank() or vectorAtRank() of a deferred column is
  /// valid only until the next read of this reader or the next pin(): use it
  /// at once.
  void pin(std::span<const ReadRange> ranges) {
    if (ranges.empty()) return;
    Batch batch{std::make_unique<OperationReadScope>(), {}};
    batch.views.reserve(ranges.size());
    {
      ReadRound round(batch.pins->scope);
      std::vector<size_t> slots;
      slots.reserve(ranges.size());
      for (const auto& range : ranges) slots.push_back(round.require(range));
      round.submit();
      round.wait();
      for (size_t i = 0; i < ranges.size(); i++) {
        if (!round.ok(slots[i])) std::rethrow_exception(round.error(slots[i]));
        batch.views.emplace_back(ranges[i].extent().offset(), round.view(slots[i]));
      }
      round.adopt();
    }
    std::sort(batch.views.begin(), batch.views.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    uint64_t first = batch.views.front().first;
    auto it = std::upper_bound(batches.begin(), batches.end(), first,
        [](uint64_t value, const Batch& entry) { return value < entry.views.front().first; });
    batches.insert(it, std::move(batch));
  }

  int64_t numVectors() const { return column.numValues(); }

  bool multiValued() const { return column.multiValued(); }

  /// Stored value (in this segment's encoding) at a global value rank
  /// (0..numVectors()-1).
  std::string_view rowAtRank(int64_t valueRank) const {
    if (deferred()) return {pinnedRow(valueRank), (size_t)valueBytes()};
    return column.valueAt(valueRank);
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
  /// Single-valued fields use the identity map or the docs bitmap.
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
