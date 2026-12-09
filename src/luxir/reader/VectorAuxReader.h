// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/impl/io.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/utils/distances.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "AuxReader.h"
#include "ReaderErrors.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/api/luxir_types.hpp"
#include "luxir/store/Directory.h"
#include "luxir/store/InputStream.h"
#include "luxir/store/ResourceReadScope.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"
#include "luxir/util/Once.h"
#include "luxir/util/VectorRotation.h"

namespace luxir {

/// Fixed-width metadata for one vector aux index entry.  VectorIndexBuilder
/// packs this struct verbatim into AuxIndexInfo.opaque_meta; the reader copies
/// it back out.  Packed so the byte layout is the struct declaration, with no
/// implicit padding.  Native endianness: aux entries are rebuilt from the
/// segments they describe, never shipped between hosts.
LUXIR_UNALIGNED_START
struct VectorAuxMeta {
  static constexpr int32_t VERSION = 4;
  int32_t version = VERSION;
  int32_t dims = 0;
  int32_t metric = 0;       // raw luxir::api::VectorMetric value
  int32_t cosineNormalizeColumnOnRescore = 0;  // bool: raw cosine column, renorm at rescore
  int32_t engine = 0;       // ENGINE_IVFPQ or ENGINE_IVFRABITQ: the overlay's codec
  int32_t nlist = 0;
  int32_t pqM = 0;          // ENGINE_IVFPQ only
  int32_t pqBits = 0;       // ENGINE_IVFPQ only
  int32_t rabitqBits = 0;   // ENGINE_IVFRABITQ only: bits per dimension

  int32_t rotationKind = 0;  // ENGINE_IVFRABITQ only: VectorRotation kind
  uint64_t rotationSeed = 0; // ENGINE_IVFRABITQ only: VectorRotation seed

  // IVF + product quantization; the FAISS header is a bare IndexIVFPQ.
  static constexpr int32_t ENGINE_IVFPQ = 1;
  // Bare IndexIVFRaBitQ in rotated space; queries use the recorded transform.
  static constexpr int32_t ENGINE_IVFRABITQ = 2;

  std::string toBytes() const {
    return std::string((const char*)this, sizeof(VectorAuxMeta));
  }

  /// Decode + validate.  Throws on size mismatch or unknown engine.
  static VectorAuxMeta fromBytes(std::string_view bytes, std::string_view auxName) {
    if (bytes.size() != sizeof(VectorAuxMeta)) {
      throw std::runtime_error(std::format(
        "VectorAuxMeta: aux '{}' has invalid opaque_meta size {} (expected {})",
        auxName, bytes.size(), sizeof(VectorAuxMeta)));
    }
    VectorAuxMeta meta;
    std::memcpy(&meta, bytes.data(), sizeof(VectorAuxMeta));
    if (meta.version != VERSION) {
      throw std::runtime_error(std::format(
        "VectorAuxMeta: aux '{}' has unsupported metadata version {}",
        auxName, (int32_t)meta.version));
    }
    if (meta.engine != ENGINE_IVFPQ && meta.engine != ENGINE_IVFRABITQ) {
      // (int32_t) copies: can't bind a reference to a packed field.
      throw std::runtime_error(std::format(
        "VectorAuxMeta: aux '{}' has unsupported vector engine {}",
        auxName, (int32_t)meta.engine));
    }
    return meta;
  }
} LUXIR_UNALIGNED_END;

/// Default IVF coarse-list count for n vectors: the sqrt(n) rule clamped to
/// [1, 4096].  Single source of truth for both the builder's per-segment
/// build-time nlist default (VectorIndexBuilder::chooseIvfNList) and the query
/// side's merge-stable REFERENCE list count, which defines the nprobe scan
/// fraction "as if one IVF index of nlist=sqrt(N)".  Keeping them on one rule
/// (and one 4096 cap) means the search-side reference cannot silently drift
/// from how segments are actually partitioned.
inline int32_t defaultIvfNList(int64_t n) {
  if (n <= 0) return 1;
  int64_t derived = (int64_t)std::sqrt((double)n);
  derived = std::clamp<int64_t>(derived, 1, 4096);
  return (int32_t)std::min<int64_t>(derived, n);
}

static_assert(sizeof(VectorAuxMeta) == 10 * sizeof(int32_t) + sizeof(uint64_t),
              "VectorAuxMeta layout is an on-disk contract");

// Intern by the disk parameters so each query rotates once per transform.
inline std::shared_ptr<const VectorRotation>
internVectorRotation(int32_t kind, int32_t dims, uint64_t seed) {
  static std::mutex mutex;
  static std::vector<std::weak_ptr<const VectorRotation>> entries;
  std::lock_guard<std::mutex> lock(mutex);
  std::erase_if(entries, [](const auto& w) { return w.expired(); });
  for (const auto& w : entries) {
    auto existing = w.lock();
    if (existing && existing->kind == kind && existing->dims == dims && existing->seed == seed) {
      return existing;
    }
  }
  auto shared = std::make_shared<const VectorRotation>(kind, dims, seed);
  entries.push_back(shared);
  return shared;
}

/// Trailing footer of a vector aux file.  The file layout (written by
/// VectorIndexBuilder, served by VectorAuxReader) keeps the FAISS blob down to
/// the index "header" (params + coarse quantizer + PQ codebooks + an empty
/// set of inverted lists) and stores the list payloads in Luxir's own layout
/// so they are served zero-copy from the file's memory view instead of being
/// deserialized into FAISS-owned RAM:
///
///   [0, H)    FAISS index blob (faiss::write_index with lists swapped empty)
///   [H8, S)   per-list sizes, int64[nlist]           (H8 = H padded to 8)
///   [S, I)    ids, uint32[ntotal], concatenated in list order
///   [I8, C)   codes, uint8[ntotal * codeSize], same order (I8 = I padded to 8);
///             codeSize is the stored row size, which RaBitQLayout splits for
///             extended codes
///   [C8, A)   amplitudes, float[ntotal * amplitudeCount], in list order
///   [.., end) this footer (8-aligned)
///
/// Ids are segment-local value ranks (the builder assigns them 0..ntotal-1),
/// so they fit in uint32; the builder rejects segments with more vectors.
///
/// Native endianness, same contract as VectorAuxMeta: aux files are rebuilt
/// from the segments they describe, never shipped between hosts.
LUXIR_UNALIGNED_START
struct VectorAuxListsFooter {
  int64_t faissHeaderBytes = 0;
  int64_t nlist = 0;
  int64_t codeSize = 0;
  int64_t ntotal = 0;
  int32_t amplitudeCount = 0;  // PQ: 0; RaBitQ 1-bit: sigma1; multi-bit: sigmaB
  int32_t reserved = 0;
  int32_t version = 0;
  int32_t magic = 0;

  static constexpr int32_t MAGIC = 0x4C495853;  // "SXIL"
  static constexpr int32_t VERSION = 5;

  static constexpr size_t align8(size_t n) noexcept { return (n + 7) & ~(size_t)7; }

  /// Section offsets within the file, derived from the footer fields.
  size_t sizesOffset() const noexcept { return align8((size_t)faissHeaderBytes); }
  size_t idsOffset() const noexcept { return sizesOffset() + (size_t)nlist * 8; }
  size_t codesOffset() const noexcept { return align8(idsOffset() + (size_t)ntotal * sizeof(uint32_t)); }
  size_t amplitudesOffset() const noexcept {
    return align8(codesOffset() + (uint64_t)ntotal * (uint64_t)codeSize);
  }
  size_t expectedFileBytes() const noexcept {
    // Unsigned multiply: ntotal/codeSize are file-controlled (read from the
    // footer before validation), so a corrupt footer could overflow a signed
    // int64 product (UB) inside the very check meant to reject it.
    return align8(amplitudesOffset() + (uint64_t)ntotal * (uint32_t)amplitudeCount * sizeof(float))
         + sizeof(VectorAuxListsFooter);
  }

  /// Decode + validate the footer at the tail of a fileBytes-long file.
  static VectorAuxListsFooter fromFileTail(const char* base, size_t fileBytes,
                                           std::string_view auxName) {
    if (fileBytes < sizeof(VectorAuxListsFooter)) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' file is {} bytes, smaller than the lists footer",
        auxName, fileBytes));
    }
    VectorAuxListsFooter f;
    std::memcpy(&f, base + fileBytes - sizeof(VectorAuxListsFooter), sizeof(f));
    if (f.magic != MAGIC) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' is not in the header+lists layout (bad magic)", auxName));
    }
    if (f.version != VERSION) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' has unsupported lists layout version {}",
        auxName, (int32_t)f.version));
    }
    size_t offset = 0, payload = fileBytes - sizeof(f);
    auto section = [&](uint64_t count, uint64_t width) {
      if (width == 0) return true;
      if (count > (payload - offset) / width) return false;
      offset += count * width;
      return true;
    };
    auto align = [&]() { return section((8 - offset % 8) % 8, 1); };
    // Consume the available bytes before multiplying or adding file-controlled
    // values. This also rejects overlapping sections and alignment overflow.
    if (f.faissHeaderBytes <= 0 || f.nlist <= 0 || f.codeSize <= 0 || f.ntotal < 0
        || f.amplitudeCount < 0 || f.amplitudeCount > 1 || f.reserved != 0
        || !section(f.faissHeaderBytes, 1) || !align()
        || !section(f.nlist, 8) || !section(f.ntotal, sizeof(uint32_t)) || !align()
        || !section(f.ntotal, f.codeSize) || !align()
        || !section(f.ntotal, (uint32_t)f.amplitudeCount * sizeof(float)) || !align()
        || offset != payload) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' lists footer does not match file size {}",
        auxName, fileBytes));
    }
    return f;
  }
} LUXIR_UNALIGNED_END;

static_assert(sizeof(VectorAuxListsFooter) == 4 * sizeof(int64_t) + 4 * sizeof(int32_t),
              "VectorAuxListsFooter layout is an on-disk contract");

// Relative to the factors following the sign bytes. The derived FAISS type
// is not standard-layout, so offsetof(SignBitFactorsWithError, f_error) is
// not portable. Its packed base and trailing float define the wire layout.
inline constexpr size_t RABITQ_F_ERROR_OFFSET = sizeof(faiss::rabitq_utils::SignBitFactors);
static_assert(RABITQ_F_ERROR_OFFSET == 2 * sizeof(float));
static_assert(sizeof(faiss::rabitq_utils::SignBitFactorsWithError) == RABITQ_F_ERROR_OFFSET + sizeof(float));

/// Stored row layout of one IVF list of RaBitQ codes. 1-bit codes keep FAISS's
/// rows. Extended codes (bits 2-9) split a list of n rows in two regions, so
/// the 1-bit pass reads only sign bits and the gate's factors:
///
///   [0, n * signStride)      per row: sign bits, then SignBitFactorsWithError
///   [.., + n * extraStride)  per row: bits - 1 planes of signBytes each (plane
///                            p holds bit p of every dimension's extra code, in
///                            the sign bits' order), then ExtraBitsFactors
///
/// Planes are padded to whole bytes, so a row can exceed FAISS's code_size by
/// up to bits - 2 bytes when dims is not a multiple of 8. 9-bit codes keep
/// FAISS's byte per dimension for the extra bits instead of 8 planes.
struct RaBitQLayout {
  using SignFactors = faiss::rabitq_utils::SignBitFactors;
  using GateFactors = faiss::rabitq_utils::SignBitFactorsWithError;
  using ExtraFactors = faiss::rabitq_utils::ExtraBitsFactors;
  size_t dims = 0, bits = 1, signBytes = 0, signStride = 0, extraStride = 0;

  RaBitQLayout(size_t dims, size_t bits)
      : dims(dims), bits(bits), signBytes((dims + 7) / 8),
        signStride(signBytes + (bits > 1 ? sizeof(GateFactors) : sizeof(SignFactors))),
        extraStride(bits > 1 ? (bytePlane() ? dims : (bits - 1) * signBytes) + sizeof(ExtraFactors) : 0) {}

  bool split() const noexcept { return bits > 1; }
  bool bytePlane() const noexcept { return bits == 9; }
  size_t rowBytes() const noexcept { return signStride + extraStride; }
  size_t faissCodeSize() const noexcept {
    return signStride + (bits > 1 ? (dims * (bits - 1) + 7) / 8 + sizeof(ExtraFactors) : 0);
  }
  const uint8_t* signRow(const uint8_t* list, size_t row) const noexcept { return list + row * signStride; }
  const uint8_t* extraRow(const uint8_t* list, size_t rows, size_t row) const noexcept {
    return list + rows * signStride + row * extraStride;
  }

  /// Writes `rows` FAISS codes as one stored list of rows * rowBytes() bytes.
  void store(const uint8_t* codes, size_t rows, uint8_t* out) const {
    if (!split()) {
      std::memcpy(out, codes, rows * signStride);
      return;
    }
    size_t exBits = bits - 1, faissSize = faissCodeSize(), packed = faissSize - signStride - sizeof(ExtraFactors);
    for (size_t row = 0; row < rows; row++) {
      const uint8_t* code = codes + row * faissSize;
      const uint8_t* ex = code + signStride;
      std::memcpy(out + row * signStride, code, signStride);
      uint8_t* extra = out + rows * signStride + row * extraStride;
      if (bytePlane()) {
        std::memcpy(extra, ex, extraStride);
        continue;
      }
      std::memset(extra, 0, exBits * signBytes);
      for (size_t i = 0; i < dims; i++) for (size_t p = 0; p < exBits; p++) {
        size_t bit = i * exBits + p;
        extra[p * signBytes + i / 8] |= (uint8_t)(((ex[bit / 8] >> (bit % 8)) & 1) << (i % 8));
      }
      std::memcpy(extra + exBits * signBytes, ex + packed, sizeof(ExtraFactors));
    }
  }

  /// Rebuilds row `row` of a stored list of `rows` rows as a FAISS code of
  /// faissCodeSize() bytes, for FAISS's distance computer.
  void faissCode(const uint8_t* list, size_t rows, size_t row, uint8_t* out) const {
    std::memcpy(out, signRow(list, row), signStride);
    if (!split()) return;
    size_t exBits = bits - 1, packed = faissCodeSize() - signStride - sizeof(ExtraFactors);
    const uint8_t* extra = extraRow(list, rows, row);
    uint8_t* ex = out + signStride;
    if (bytePlane()) {
      std::memcpy(ex, extra, extraStride);
      return;
    }
    std::memset(ex, 0, packed);
    for (size_t i = 0; i < dims; i++) for (size_t p = 0; p < exBits; p++) {
      size_t bit = i * exBits + p;
      ex[bit / 8] |= (uint8_t)(((extra[p * signBytes + i / 8] >> (i % 8)) & 1) << (bit % 8));
    }
    std::memcpy(ex + packed, extra + exBits * signBytes, sizeof(ExtraFactors));
  }
};

struct RaBitQAmplitudes {
  const float* values = nullptr;
  std::span<const size_t> offsets;

  std::span<const float> list(size_t listNo) const noexcept {
    return {values + offsets[listNo], offsets[listNo + 1] - offsets[listNo]};
  }
};

/// Read-only faiss::InvertedLists serving codes + ids directly out of the aux
/// file's memory view (mmap for FSDirectory, owned buffer for RAMDir): FAISS
/// list scans read zero-copy through Directory instead of from a deserialized
/// RAM copy. The owning VectorAuxReader keeps the backing InputFile and pins alive
/// for the lifetime of the index.  ReadOnlyInvertedLists supplies throwing
/// add/update/resize.
///
/// Ids are stored as uint32 value ranks. Luxir's scan loops read them through
/// ids32(); the FAISS get_ids() contract (idx_t*) is met by materializing a
/// widened copy that release_ids() frees, which only FAISS-driven searches
/// (tests, tooling) pay for.
class MmapInvertedLists final : public faiss::ReadOnlyInvertedLists {
  const uint32_t* ids;          // all lists' ids, concatenated in list order
  const uint8_t* codes;         // all lists' codes, same order
  size_t rowBytes;              // stored bytes per row (RaBitQLayout::rowBytes)
  std::vector<size_t> offsets;  // prefix sums of list sizes, nlist+1 entries

public:
  MmapInvertedLists(size_t nlist, size_t codeSize, size_t rowBytes, const int64_t* listSizes,
                    const uint32_t* ids, const uint8_t* codes)
    : faiss::ReadOnlyInvertedLists(nlist, codeSize), ids(ids), codes(codes), rowBytes(rowBytes) {
    offsets.resize(nlist + 1);
    offsets[0] = 0;
    for (size_t i = 0; i < nlist; i++) {
      offsets[i + 1] = offsets[i] + (size_t)listSizes[i];
    }
  }

  size_t totalSize() const noexcept { return offsets.back(); }
  std::span<const size_t> listOffsets() const noexcept { return offsets; }

  size_t list_size(size_t listNo) const override {
    return offsets[listNo + 1] - offsets[listNo];
  }
  const uint8_t* get_codes(size_t listNo) const override {
    return codes + offsets[listNo] * rowBytes;
  }
  std::span<const uint32_t> ids32(size_t listNo) const noexcept {
    return {ids + offsets[listNo], list_size(listNo)};
  }
  const faiss::idx_t* get_ids(size_t listNo) const override {
    auto narrow = ids32(listNo);
    auto* wide = new faiss::idx_t[narrow.size()];
    std::copy(narrow.begin(), narrow.end(), wide);
    return wide;
  }
  void release_ids(size_t, const faiss::idx_t* wide) const override { delete[] wide; }
  faiss::idx_t get_single_id(size_t listNo, size_t offset) const override {
    assert(offset < list_size(listNo));
    return (faiss::idx_t)ids32(listNo)[offset];
  }
};

/// AuxReader for kind == "vector_faiss".  Holds a deserialized faiss::Index
/// lazily decoded from the single eagerly-opened file referenced by
/// AuxIndexInfo.files(0), plus the VectorAuxMeta decoded out of
/// AuxIndexInfo.opaque_meta.
///
/// Contract (matches VectorIndexBuilder): one IVF file (IVF+RaBitQ or IVF+PQ) per segment
/// overlay.
/// Both single- and multi-valued vector fields are supported: every vector is
/// its own segment-local FAISS id, and KnnQuery maps each id back via the
/// valueRank->docId column. The file identity is captured at IndexReader open;
/// cold reads remain retention-bounded. First use pins the overlay and lazily
/// builds the cached FAISS index.
class VectorAuxReader : public AuxReader {
  std::string name;
  std::string field;
  std::shared_ptr<InputFile> file;
  ResourceReadScope reads = ResourceReadScope(ReadRole::PERSISTENT);
  ReadView bytes;
  mutable OnceFlag loadOnce;
  // Declared before faissIndex so the index is destroyed first; the index
  // never owns the lists (replace_invlists own=false).
  mutable std::unique_ptr<MmapInvertedLists> mmapLists;
  mutable std::unique_ptr<faiss::Index> faissIndex;
  // ENGINE_IVFRABITQ: the random rotation the IVF index was built behind
  // (shared across overlays by internVectorRotation); null otherwise.
  mutable std::shared_ptr<const VectorRotation> rotation;
  mutable RaBitQAmplitudes amplitudes;
  VectorAuxMeta meta;
  VectorAuxListsFooter footer;
  mutable std::mutex unitCountMutex;
  mutable std::vector<std::pair<std::string, int64_t>> unitCounts;
  std::string segment;  // The owning segment, named when the bytes are invalid; empty outside a segment.

  // Runs a step that only decodes bytes already held, so what it rejects is
  // invalid bytes: SegmentCorruptError naming the segment, when there is one.
  template <class Step>
  void decoding(Step&& step) const {
    if (segment.empty()) return step();
    try {
      step();
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const ApiError&) {
      throw;
    } catch (const std::exception& e) {
      corruptSegment(segment, std::format("overlay '{}': {}", name, e.what()));
    }
  }

  // Checks the footer, the list sizes and the amplitudes, once on open.
  void checkLayout() {
    const char* base = bytes.data();
    footer = VectorAuxListsFooter::fromFileTail(base, bytes.size(), this->name);
    if (footer.amplitudeCount != (isRaBitQ() ? 1 : 0)) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' amplitude layout does not match codec", this->name));
    }
    const int64_t* sizes = (const int64_t*)(base + footer.sizesOffset());
    int64_t remaining = footer.ntotal;
    for (int64_t i = 0; i < footer.nlist; i++) {
      if (sizes[i] < 0 || sizes[i] > remaining) {
        throw std::runtime_error("VectorAuxReader: invalid list size");
      }
      remaining -= sizes[i];
    }
    if (remaining != 0) throw std::runtime_error("VectorAuxReader: list sizes do not match ntotal");
    // Validate once on open; list scans use unchecked, sequential float loads.
    if (isRaBitQ()) {
      const float* values = (const float*)(base + footer.amplitudesOffset());
      for (int64_t i = 0; i < footer.ntotal; i++) {
        if (!std::isfinite(values[i]) || values[i] < 0) {
          throw std::runtime_error("VectorAuxReader: invalid RaBitQ amplitude");
        }
      }
    }
  }

public:
  static constexpr std::string_view KIND = "vector_faiss";

  static bool usePrecomputedTable(faiss::MetricType metric, bool byResidual,
                                  int64_t nlist, int64_t m, int64_t ksub, int64_t ntotal, int32_t dims) {
    // Bound the L2 residual table by the raw vector size, in floats.
    return metric == faiss::METRIC_L2 && byResidual && (double)nlist * m * ksub <= (double)ntotal * dims;
  }

  VectorAuxReader(std::string name, std::string field,
                  uint64_t gen, uint64_t builtCoreGen,
                  std::shared_ptr<InputFile> file,
                  const VectorAuxMeta& meta, std::string_view segment = {})
    : AuxReader(gen, builtCoreGen),
      name(std::move(name)), field(std::move(field)),
      file(std::move(file)), bytes(reads.scope.pin(ReadPart::wholeFile(*this->file, PartKind::VECTORS).whole())),
      meta(meta), segment(segment) {
    decoding([this] { checkLayout(); });
  }
  // Physical populations depend on the immutable source column and ownership,
  // not on a query domain or a live-docs generation. One scalar per ancestor.
  template <class Count> int64_t unitsWithValue(std::string_view ancestor, Count count) const {
    std::lock_guard lock(unitCountMutex);
    for (const auto& [path, units] : unitCounts) if (path == ancestor) return units;
    int64_t units = count();
    unitCounts.emplace_back(ancestor, units);
    return units;
  }

  std::string_view getKind() const override { return KIND; }
  std::string_view getName() const override { return name; }
  std::string_view getField() const noexcept { return field; }
  int32_t getDims() const noexcept { return meta.dims; }
  int32_t getMetric() const noexcept { return meta.metric; }
  bool shouldNormalizeColumnOnCosineRescore() const noexcept {
    return meta.cosineNormalizeColumnOnRescore != 0;
  }
  int32_t getEngine() const noexcept { return meta.engine; }
  bool isRaBitQ() const noexcept { return meta.engine == VectorAuxMeta::ENGINE_IVFRABITQ; }
  int32_t getNList() const noexcept { return meta.nlist; }
  int32_t getPqM() const noexcept { return meta.pqM; }
  int32_t getPqBits() const noexcept { return meta.pqBits; }
  int32_t getRaBitQBits() const noexcept { return meta.rabitqBits; }
  bool scoresAreExact() const noexcept { return false; }

  /// The rotation queries must pass through before reaching getFaissIndex()
  /// (ENGINE_IVFRABITQ), or null.  Valid after getFaissIndex().
  const VectorRotation* getRotation() const noexcept { return rotation.get(); }
  const RaBitQAmplitudes& getAmplitudes() const { getFaissIndex(); return amplitudes; }
  /// The file-backed inverted lists behind getFaissIndex().
  const MmapInvertedLists& getLists() const { getFaissIndex(); return *mmapLists; }

  // Search-time entry point: the IVF index (for ENGINE_IVFRABITQ, the index
  // behind the rotation; see getRotation).  Decode is lazy and once-only;
  // faiss::Index::search is thread-safe for concurrent readers after
  // construction.  Only the FAISS header (params + coarse quantizer + PQ
  // codebooks) is deserialized into RAM; the inverted-list
  // payloads are served zero-copy from the file's memory view via
  // MmapInvertedLists (see VectorAuxListsFooter).
  faiss::Index* getFaissIndex() const {
    auto load = [this]() {
      const char* base = bytes.data();

      BufferIOReader io(base, (size_t)footer.faissHeaderBytes);
      std::unique_ptr<faiss::Index> idx(faiss::read_index(&io, faiss::IO_FLAG_SKIP_PRECOMPUTE_TABLE));
      if (!idx) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: read_index returned null for {}", name));
      }
      if (idx->d != meta.dims) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: dims mismatch for aux '{}': index has {}, opaque_meta says {}",
          name, (int)idx->d, (int32_t)meta.dims));
      }
      std::shared_ptr<const VectorRotation> rot;
      if (isRaBitQ()) {
        auto* rq = dynamic_cast<faiss::IndexIVFRaBitQ*>(idx.get());
        if (rq == nullptr) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: aux '{}' header is not an IVF+RaBitQ index", name));
        }
        if (rq->rabitq.nb_bits != (size_t)meta.rabitqBits) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: RaBitQ bits mismatch for aux '{}': index has {}, opaque_meta says {}",
            name, rq->rabitq.nb_bits, (int32_t)meta.rabitqBits));
        }
        if (meta.rotationKind != VectorRotation::FHT_KAC) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: aux '{}' has unsupported rotation kind {}",
            name, (int32_t)meta.rotationKind));
        }
        rot = internVectorRotation(meta.rotationKind, meta.dims, meta.rotationSeed);
      }
      auto* ivf = dynamic_cast<faiss::IndexIVF*>(idx.get());
      if (ivf == nullptr) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' header is not an IVF index", name));
      }
      if (ivf->nlist != (size_t)meta.nlist) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: nlist mismatch for aux '{}': index has {}, opaque_meta says {}",
          name, ivf->nlist, (int32_t)meta.nlist));
      }
      auto* rabitqIndex = dynamic_cast<faiss::IndexIVFRaBitQ*>(idx.get());
      size_t rowBytes = rabitqIndex ? RaBitQLayout((size_t)ivf->d, rabitqIndex->rabitq.nb_bits).rowBytes()
                                    : ivf->code_size;
      if ((int64_t)ivf->nlist != footer.nlist
          || (int64_t)rowBytes != footer.codeSize
          || ivf->ntotal != footer.ntotal) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' lists footer (nlist={} codeSize={} ntotal={}) "
          "does not match index header (nlist={} codeSize={} ntotal={})",
          name, (int64_t)footer.nlist, (int64_t)footer.codeSize, (int64_t)footer.ntotal,
          ivf->nlist, rowBytes, ivf->ntotal));
      }

      if (auto* pq = dynamic_cast<faiss::IndexIVFPQ*>(idx.get())) {
        pq->use_precomputed_table = -1;
        if (usePrecomputedTable(pq->metric_type, pq->by_residual,
                                pq->nlist, pq->pq.M, pq->pq.ksub, pq->ntotal, pq->d)) {
          pq->use_precomputed_table = 1;
          pq->precompute_table();
        }
      }

      const int64_t* sizes = (const int64_t*)(base + footer.sizesOffset());
      const uint32_t* listIds = (const uint32_t*)(base + footer.idsOffset());
      const uint8_t* listCodes = (const uint8_t*)(base + footer.codesOffset());
      assert(((uintptr_t)sizes % 8) == 0 && ((uintptr_t)listIds % 8) == 0
             && ((uintptr_t)listCodes % 8) == 0);
      auto lists = std::make_unique<MmapInvertedLists>(
        (size_t)footer.nlist, ivf->code_size, rowBytes, sizes, listIds, listCodes);
      if ((int64_t)lists->totalSize() != footer.ntotal) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' list sizes sum to {}, expected ntotal {}",
          name, lists->totalSize(), (int64_t)footer.ntotal));
      }
      // Drops the empty ArrayInvertedLists the header deserialized with; the
      // index does not own the mmap lists (this reader does, alongside the
      // file view they point into).
      ivf->replace_invlists(lists.get(), /*own=*/false);
      mmapLists = std::move(lists);
      faissIndex = std::move(idx);
      rotation = std::move(rot);
      amplitudes = {(const float*)(base + footer.amplitudesOffset()),
                    mmapLists->listOffsets()};
    };
    callOnce(loadOnce, [&] { decoding(load); });
    return faissIndex.get();
  }

  /// Open the FAISS index referenced by `info`.  Returns nullptr when the
  /// file is missing and missingFileOK is true (caller should re-parse
  /// IndexInfo and retry).
  static std::shared_ptr<VectorAuxReader> open(Directory& dir,
                                               const luxir::api::AuxIndexInfo& info,
                                               bool missingFileOK, OpenOptions options = {.expectSynced = true}) {
    // V1 layout: exactly one file per vector aux entry.
    if (info.files.size() != 1) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: expected 1 file, got {} for aux '{}'",
        info.files.size(), info.name));
    }
    std::string_view fname = info.files[0].name;

    // expectSynced=true: aux files were fsynced before the IndexInfo that
    // references them was published, same contract as segment files.
    options.size = info.files[0].size;
    auto file = dir.openFile(fname, options);
    if (file == nullptr) {
      if (missingFileOK) {
        LOG_TRACE("VectorAuxReader::open: file {} missing for aux '{}', will retry",
                  fname, info.name);
        return nullptr;
      }
      throw std::filesystem::filesystem_error(
        std::format("Missing aux index file '{}' for aux '{}'", fname, info.name),
        std::make_error_code(std::errc::no_such_file_or_directory));
    }
    return open(std::move(file), info);
  }

  /// Opens the reader over the entry's file, already open. With `segment`,
  /// invalid bytes are reported as that segment's SegmentCorruptError, now or
  /// when the FAISS header is decoded.
  static std::shared_ptr<VectorAuxReader> open(std::shared_ptr<InputFile> file,
                                               const luxir::api::AuxIndexInfo& info,
                                               std::string_view segment = {}) {
    if (info.files.size() != 1) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: expected 1 file, got {} for aux '{}'",
        info.files.size(), info.name));
    }
    VectorAuxMeta meta = VectorAuxMeta::fromBytes(std::string_view((const char*)info.opaque_meta.data(), info.opaque_meta.size()), info.name);

    // Residency rule: index data must NOT be force-resident.  IVF/IVF+PQ list
    // payloads are served zero-copy from the file's memory view via
    // MmapInvertedLists (see VectorAuxListsFooter); only the small routing
    // model (centroids + PQ codebooks) is deserialized into RAM.
    //
    // Stay-on-disk story for other index types when we add them:
    //   - HNSW: FAISS 1.14.1's IO_FLAG_MMAP_IFC can mmap both the graph
    //     adjacency (hnsw.neighbors) and the vectors (IndexFlat.codes), copying
    //     only ~12 B/vector of per-node metadata (levels/offsets) into RAM.
    //     Caveat: random-access graph traversal still churns its working
    //     set under memory pressure (the durable cost is the access pattern, not
    //     forced residency), so mmap helps HNSW less than it helps the sequential
    //     IVF / IVF+PQ list scans.
    //   - PQ standalone, NSG, NN-Descent: in-memory; same IO_FLAG_MMAP_IFC
    //     route as HNSW when they matter.
    //
    // Likely tiering once past v1: brute-force-over-column for small segments,
    // HNSW for RAM-fit mid-size, IVF + mmap lists for large.
    return std::make_shared<VectorAuxReader>(
      std::string(info.name), std::string(info.field),
      info.gen, info.built_core_gen, std::move(file), meta, segment);
  }

private:
  /// faiss::IOReader backed by a contiguous in-memory buffer.  Our Directory
  /// implementations expose the whole file as a memory view (mmap for FSDir,
  /// owned buffer for RAMDir), so we can hand FAISS a sequential reader
  /// without copying.  faiss::read_index copies what it needs into the
  /// returned Index, so the buffer doesn't need to outlive the call.
  class BufferIOReader : public faiss::IOReader {
    const char* data;
    size_t size;
    size_t pos = 0;

  public:
    BufferIOReader(const char* d, size_t s) : data(d), size(s) {}

    size_t operator()(void* ptr, size_t itemSize, size_t nitems) override {
      if (itemSize == 0) return nitems;
      size_t avail = (size - pos) / itemSize;
      size_t toRead = std::min(nitems, avail);
      std::memcpy(ptr, data + pos, toRead * itemSize);
      pos += toRead * itemSize;
      return toRead;
    }
  };
};

} // namespace luxir
