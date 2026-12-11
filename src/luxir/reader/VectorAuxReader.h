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
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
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
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ResourceReadScope.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"
#include "luxir/util/VectorRotation.h"
#include "luxir/query/RaBitQScorer.h"

namespace luxir {

/// Fixed-width metadata for one vector aux index entry.  VectorIndexBuilder
/// packs this struct verbatim into AuxIndexInfo.opaque_meta; the reader copies
/// it back out.  Packed so the byte layout is the struct declaration, with no
/// implicit padding.  Native endianness: aux entries are rebuilt from the
/// segments they describe, never shipped between hosts.
LUXIR_UNALIGNED_START
struct VectorAuxMeta {
  static constexpr int32_t VERSION = 6;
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
  // Length of the FAISS blob at the head of the file. With nlist and the
  // file size the manifest records, it places the open's reads (the blob, the
  // list sizes and the footer) before anything is read.
  int64_t faissHeaderBytes = 0;
  int32_t listLayout = LIST_ROWS;

  // List codes row by row, the FAISS layout.
  static constexpr int32_t LIST_ROWS = 0;
  // 1-bit RaBitQ only: the row codes, and each list's rows again in
  // RaBitQBlockLayout for the block kernel.
  static constexpr int32_t LIST_ROWS_AND_BLOCKS = 1;

  // IVF + product quantization; the FAISS header is a bare IndexIVFPQ.
  static constexpr int32_t ENGINE_IVFPQ = 1;
  // Bare IndexIVFRaBitQ in rotated space; queries use the recorded transform.
  static constexpr int32_t ENGINE_IVFRABITQ = 2;

  std::string toBytes() const {
    return std::string((const char*)this, sizeof(VectorAuxMeta));
  }

  /// Decode + validate.  Throws on a size or version mismatch, an unknown
  /// engine, or a layout that places nothing.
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
    if (meta.nlist <= 0 || meta.faissHeaderBytes <= 0) {
      throw std::runtime_error(std::format(
        "VectorAuxMeta: aux '{}' has an invalid layout (nlist={} faissHeaderBytes={})",
        auxName, (int32_t)meta.nlist, (int64_t)meta.faissHeaderBytes));
    }
    // The reader checks the code bits against the index header.
    if (meta.listLayout != LIST_ROWS && (meta.listLayout != LIST_ROWS_AND_BLOCKS
        || meta.engine != ENGINE_IVFRABITQ || !RaBitQBlockLayout::supports(meta.dims))) {
      throw std::runtime_error(std::format(
        "VectorAuxMeta: aux '{}' has unsupported list layout {}",
        auxName, (int32_t)meta.listLayout));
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

static_assert(sizeof(VectorAuxMeta) == 11 * sizeof(int32_t) + sizeof(uint64_t) + sizeof(int64_t),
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
/// set of inverted lists) and stores the list payloads in Luxir's own layout,
/// each list contiguous, so a scan reads the byte range of the lists it probes
/// and nothing else:
///
///   [0, H)    FAISS index blob (faiss::write_index with lists swapped empty)
///   [H8, L)   per-list sizes, int64[nlist]           (H8 = H padded to 8)
///   [L, F)    the lists in list order; list i of n vectors is
///               ids uint32[n] | pad8 | codes uint8[n * codeSize] | pad8 |
///               amplitudes float[n * amplitudeCount] | pad8 |
///               [pad64 | blocks (blocks(n) * blockBytes) | pad8]
///   [F, end)  this footer (8-aligned)
///
/// The blocks are the list's 1-bit codes again in RaBitQBlockLayout
/// (VectorAuxMeta::LIST_ROWS_AND_BLOCKS; blockBytes 0 otherwise), from a
/// 64-byte aligned file offset.
///
/// A list's offset is L plus the bytes of the lists before it (prefix sums of
/// listEnd over the sizes); there is no offset table. The metadata records H
/// and nlist, so the open reads [0, L) and the footer in one round.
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
  int64_t blockBytes = 0;      // one RaBitQBlockLayout block; 0: no blocks
  int32_t amplitudeCount = 0;  // PQ: 0; RaBitQ 1-bit: sigma1; multi-bit: sigmaB
  int32_t reserved = 0;
  int32_t version = 0;
  int32_t magic = 0;

  static constexpr int32_t MAGIC = 0x4C495853;  // "SXIL"
  static constexpr int32_t VERSION = 6;
  static constexpr uint64_t BLOCK_ALIGN = 64;

  static constexpr uint64_t align8(uint64_t n) noexcept { return (n + 7) & ~(uint64_t)7; }
  static constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~(uint64_t)63; }

  /// Where the open's reads end: the FAISS blob and the list sizes.
  static constexpr uint64_t headBytes(uint64_t faissHeaderBytes, uint64_t nlist) noexcept {
    return align8(faissHeaderBytes) + nlist * 8;
  }
  uint64_t sizesOffset() const noexcept { return align8((uint64_t)faissHeaderBytes); }
  uint64_t listsOffset() const noexcept { return headBytes((uint64_t)faissHeaderBytes, (uint64_t)nlist); }
  /// Within a list of n vectors: where its codes, amplitudes and blocks
  /// start. Callers keep n <= ntotal, which the footer bounds by the file.
  uint64_t codesOffsetIn(uint64_t n) const noexcept { return align8(n * sizeof(uint32_t)); }
  uint64_t amplitudesOffsetIn(uint64_t n) const noexcept { return align8(codesOffsetIn(n) + n * (uint64_t)codeSize); }
  uint64_t amplitudesEndIn(uint64_t n) const noexcept {
    return align8(amplitudesOffsetIn(n) + n * (uint32_t)amplitudeCount * sizeof(float));
  }
  /// Blocks start on a 64-byte file offset, so they depend on the list's.
  uint64_t blocksOffsetIn(uint64_t start, uint64_t n) const noexcept {
    return align64(start + amplitudesEndIn(n)) - start;
  }
  /// The file offset where a list of n vectors starting at `start` ends.
  uint64_t listEnd(uint64_t start, uint64_t n) const noexcept {
    if (blockBytes == 0 || n == 0) return start + amplitudesEndIn(n);
    return align8(start + blocksOffsetIn(start, n) + RaBitQBlockLayout::blocks(n) * (uint64_t)blockBytes);
  }

  /// Decode + validate the footer, given its bytes and the file's size. The
  /// lists' total length is checked against the sizes once they are read.
  static VectorAuxListsFooter fromBytes(const char* bytes, uint64_t fileBytes, std::string_view auxName) {
    if (fileBytes < sizeof(VectorAuxListsFooter)) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' file is {} bytes, smaller than the lists footer",
        auxName, fileBytes));
    }
    VectorAuxListsFooter f;
    std::memcpy(&f, bytes, sizeof(f));
    if (f.magic != MAGIC) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' is not in the header+lists layout (bad magic)", auxName));
    }
    if (f.version != VERSION) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' has unsupported lists layout version {}",
        auxName, (int32_t)f.version));
    }
    uint64_t offset = 0, payload = fileBytes - sizeof(f);
    auto section = [&](uint64_t count, uint64_t width) {
      if (width == 0) return true;
      if (count > (payload - offset) / width) return false;
      offset += count * width;
      return true;
    };
    auto align = [&]() { return section((8 - offset % 8) % 8, 1); };
    // Consume the available bytes before multiplying or adding file-controlled
    // values. The lists need at least their unpadded sections.
    if (f.faissHeaderBytes <= 0 || f.nlist <= 0 || f.codeSize <= 0 || f.ntotal < 0
        || f.amplitudeCount < 0 || f.amplitudeCount > 1 || f.reserved != 0 || f.blockBytes < 0
        || !section((uint64_t)f.faissHeaderBytes, 1) || !align() || !section((uint64_t)f.nlist, 8)
        || !section((uint64_t)f.ntotal, sizeof(uint32_t)) || !section((uint64_t)f.ntotal, (uint64_t)f.codeSize)
        || !section((uint64_t)f.ntotal, (uint32_t)f.amplitudeCount * sizeof(float))
        || !section(RaBitQBlockLayout::blocks((uint64_t)f.ntotal), (uint64_t)f.blockBytes)) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' lists footer does not match file size {}",
        auxName, fileBytes));
    }
    return f;
  }

  /// Decode + validate the footer at the tail of a fileBytes-long file.
  static VectorAuxListsFooter fromFileTail(const char* base, size_t fileBytes, std::string_view auxName) {
    if (fileBytes < sizeof(VectorAuxListsFooter)) return fromBytes(base, fileBytes, auxName);
    return fromBytes(base + fileBytes - sizeof(VectorAuxListsFooter), fileBytes, auxName);
  }
} LUXIR_UNALIGNED_END;

static_assert(sizeof(VectorAuxListsFooter) == 5 * sizeof(int64_t) + 4 * sizeof(int32_t),
              "VectorAuxListsFooter layout is an on-disk contract");

// Relative to the factors following the sign bytes. The derived FAISS type
// is not standard-layout, so offsetof(SignBitFactorsWithError, f_error) is
// not portable. Its packed base and trailing float define the wire layout.
inline constexpr size_t RABITQ_F_ERROR_OFFSET = sizeof(faiss::rabitq_utils::SignBitFactors);
static_assert(RABITQ_F_ERROR_OFFSET == 2 * sizeof(float));
static_assert(sizeof(faiss::rabitq_utils::SignBitFactorsWithError) == RABITQ_F_ERROR_OFFSET + sizeof(float));

/// Read-only faiss::InvertedLists over an overlay's contiguous lists (see
/// VectorAuxListsFooter). Only the list sizes and their byte offsets are in
/// RAM. On a direct image (a mapping, or RAM) every list is read in place.
/// On a cached image the kNN scan reads a round's lists in one ReadRound and
/// passes each list's bytes to list(); nothing stays pinned between rounds.
///
/// FAISS's own calls (get_codes, get_ids, get_single_id: tests and tooling,
/// never the kNN scan) read a cached list with a blocking pin and return a
/// copy that release_codes / release_ids free. Ids are stored as uint32 value
/// ranks; get_ids() widens them into a copy on either image.
/// ReadOnlyInvertedLists supplies throwing add/update/resize.
class OverlayInvertedLists final : public faiss::ReadOnlyInvertedLists {
  VectorAuxListsFooter layout;
  std::vector<uint64_t> offsets;  // file offset of each list, nlist+1 entries
  std::vector<uint32_t> sizes;
  ReadPart part;                  // the whole file, as VECTOR_LISTS
  const char* base;               // a direct image's bytes; null on a cached image
  InputFile* advisable;           // the file when its image is read by page faults, else null

public:
  /// One list's sections, from a pointer to its first byte.
  struct List {
    const uint32_t* ids = nullptr;
    const uint8_t* codes = nullptr;
    const float* amplitudes = nullptr;  // null without amplitudes
    const uint8_t* blocks = nullptr;    // RaBitQBlockLayout blocks; null without
    size_t count = 0;
  };

  /// Validates the sizes against the footer and the file: they sum to ntotal
  /// and the lists end where the footer starts.
  OverlayInvertedLists(const VectorAuxListsFooter& layout, const int64_t* listSizes,
                       InputFile& file, const char* base, std::string_view auxName)
    : faiss::ReadOnlyInvertedLists((size_t)layout.nlist, (size_t)layout.codeSize), layout(layout),
      part(ReadPart::wholeFile(file, PartKind::VECTOR_LISTS)), base(base),
      advisable(base && ReadAdvice::isDirect(file) ? &file : nullptr) {
    offsets.resize(nlist + 1);
    sizes.resize(nlist);
    uint64_t end = layout.listsOffset();
    int64_t remaining = layout.ntotal;
    for (size_t i = 0; i < nlist; i++) {
      if (listSizes[i] < 0 || listSizes[i] > remaining) {
        throw std::runtime_error(std::format("VectorAuxReader: aux '{}' has an invalid list size", auxName));
      }
      remaining -= listSizes[i];
      sizes[i] = (uint32_t)listSizes[i];
      offsets[i] = end;
      end = layout.listEnd(end, sizes[i]);
    }
    offsets[nlist] = end;
    if (remaining != 0) {
      throw std::runtime_error(std::format("VectorAuxReader: aux '{}' list sizes do not match ntotal", auxName));
    }
    if (end != (uint64_t)file.size() - sizeof(VectorAuxListsFooter)) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' lists end at {}, not at the footer of a {}-byte file",
        auxName, end, file.size()));
    }
  }

  bool direct() const noexcept { return base != nullptr; }
  bool hasAmplitudes() const noexcept { return layout.amplitudeCount != 0; }
  /// Bytes of one RaBitQBlockLayout block, or 0 when the lists have none.
  size_t blockBytes() const noexcept { return (size_t)layout.blockBytes; }
  /// The file where read-ahead advice helps (a direct image read by page
  /// faults), else null. Its lists are at offsetOf(l) to offsetOf(l + 1).
  InputFile* adviseFile() const noexcept { return advisable; }
  uint64_t offsetOf(size_t listNo) const noexcept { return offsets[listNo]; }
  /// The file offset of the middle row's code of a non-empty list.
  uint64_t middleCodeOffset(size_t listNo) const noexcept {
    uint64_t n = sizes[listNo];
    return offsets[listNo] + layout.codesOffsetIn(n) + n / 2 * (uint64_t)layout.codeSize;
  }
  /// The bytes of lists [first, last), contiguous in the file.
  uint64_t bytesOf(size_t first, size_t last) const noexcept { return offsets[last] - offsets[first]; }
  ReadRange range(size_t first, size_t last) const { return part.subrange(offsets[first], bytesOf(first, last)); }
  /// A direct image's bytes of a list.
  const char* directBytes(size_t listNo) const noexcept { return base + offsets[listNo]; }

  List list(size_t listNo, const char* bytes) const noexcept {
    uint64_t n = sizes[listNo];
    return {(const uint32_t*)bytes, (const uint8_t*)(bytes + layout.codesOffsetIn(n)),
            layout.amplitudeCount ? (const float*)(bytes + layout.amplitudesOffsetIn(n)) : nullptr,
            layout.blockBytes && n ? (const uint8_t*)(bytes + layout.blocksOffsetIn(offsets[listNo], n)) : nullptr,
            (size_t)n};
  }

  /// Runs f(List) over a list: in place on a direct image, else over a
  /// blocking pin released when f returns.
  template <class F>
  decltype(auto) withList(size_t listNo, F&& f) const {
    if (base) return f(list(listNo, directBytes(listNo)));
    if (sizes[listNo] == 0) return f(List{});
    OperationReadScope pins;
    return f(list(listNo, pins.scope.pin(range(listNo, listNo + 1)).data()));
  }

  size_t list_size(size_t listNo) const override { return sizes[listNo]; }
  const uint8_t* get_codes(size_t listNo) const override {
    if (base) return list(listNo, directBytes(listNo)).codes;
    return withList(listNo, [&](const List& l) {
      auto* copy = new uint8_t[std::max<size_t>(1, l.count * code_size)];
      if (l.count) std::memcpy(copy, l.codes, l.count * code_size);
      return (const uint8_t*)copy;
    });
  }
  void release_codes(size_t, const uint8_t* codes) const override {
    if (!base) delete[] codes;
  }
  const faiss::idx_t* get_ids(size_t listNo) const override {
    return withList(listNo, [](const List& l) {
      auto* wide = new faiss::idx_t[std::max<size_t>(1, l.count)];
      std::copy(l.ids, l.ids + l.count, wide);
      return (const faiss::idx_t*)wide;
    });
  }
  void release_ids(size_t, const faiss::idx_t* wide) const override { delete[] wide; }
  faiss::idx_t get_single_id(size_t listNo, size_t offset) const override {
    assert(offset < list_size(listNo));
    return withList(listNo, [&](const List& l) { return (faiss::idx_t)l.ids[offset]; });
  }
};

/// AuxReader for kind == "vector_faiss": one IVF file (IVF+RaBitQ or IVF+PQ)
/// per segment overlay, AuxIndexInfo.files(0), plus the VectorAuxMeta decoded
/// out of AuxIndexInfo.opaque_meta. Both single- and multi-valued vector
/// fields are supported: every vector is its own segment-local FAISS id, and
/// KnnQuery maps each id back via the valueRank->docId column.
///
/// Construction reads nothing. load() decodes the FAISS header (params,
/// coarse quantizer, codebooks: copied onto the heap by faiss::read_index) and
/// the list sizes. On cached images it reads them for many overlays in one
/// round and pins nothing past it; a failed load leaves the reader unloaded,
/// and the next load retries. Lists are read per scan (OverlayInvertedLists).
/// A list's RaBitQ amplitudes are validated on its first scan, which reads
/// them anyway, so a corrupt amplitude fails only the queries reaching it.
class VectorAuxReader : public AuxReader {
  std::string name;
  std::string field;
  std::shared_ptr<InputFile> file;
  VectorAuxMeta meta;
  std::string segment;  // The owning segment, named when the bytes are invalid; empty outside a segment.
  // A direct image's whole file, a free view; a cached image pins nothing.
  ResourceReadScope directReads = ResourceReadScope(ReadRole::PERSISTENT);
  const char* directBase = nullptr;
  mutable std::mutex loadMutex;
  mutable std::atomic<bool> loaded{false};
  // Declared before faissIndex so the index is destroyed first; the index
  // never owns the lists (replace_invlists own=false).
  mutable std::unique_ptr<OverlayInvertedLists> lists;
  mutable std::unique_ptr<faiss::Index> faissIndex;
  // ENGINE_IVFRABITQ: the random rotation the IVF index was built behind
  // (shared across overlays by internVectorRotation); null otherwise.
  mutable std::shared_ptr<const VectorRotation> rotation;
  // One bit per list whose amplitudes were found valid. Two first scans may
  // both validate a list; the bytes are immutable, so that is harmless.
  mutable std::unique_ptr<std::atomic<uint64_t>[]> checkedAmplitudes;
  mutable std::mutex unitCountMutex;
  mutable std::vector<std::pair<std::string, int64_t>> unitCounts;

  // Runs a step that only decodes bytes already read, so what it rejects is
  // invalid bytes: SegmentCorruptError naming the segment, when there is one.
  template <class Step>
  static void decodingFor(std::string_view segment, std::string_view name, Step&& step) {
    if (segment.empty()) return step();
    try {
      step();
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const ApiError&) {
      throw;
    } catch (const std::exception& e) {
      corruptSegmentFrom(e, segment, std::format("overlay '{}': {}", name, e.what()));
    }
  }
  template <class Step>
  void decoding(Step&& step) const { decodingFor(segment, name, std::forward<Step>(step)); }

  uint64_t headBytes() const noexcept {
    return VectorAuxListsFooter::headBytes((uint64_t)meta.faissHeaderBytes, (uint64_t)meta.nlist);
  }
  ReadRange headRange() const { return ReadPart(*file, 0, headBytes(), PartKind::HEADER).whole(); }
  ReadRange footerRange() const {
    return ReadPart(*file, file->size() - sizeof(VectorAuxListsFooter), sizeof(VectorAuxListsFooter), PartKind::HEADER).whole();
  }

  // Decodes the footer, the list sizes and the FAISS header from bytes read
  // by load(): `head` is [0, headBytes()), `tail` the footer.
  void decode(const char* head, const char* tail) const {
    std::lock_guard lock(loadMutex);
    if (loaded.load(std::memory_order_relaxed)) return;
    decoding([&] {
      auto footer = VectorAuxListsFooter::fromBytes(tail, file->size(), name);
      if (footer.faissHeaderBytes != meta.faissHeaderBytes || footer.nlist != meta.nlist) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' lists footer (faissHeaderBytes={} nlist={}) "
          "does not match its metadata (faissHeaderBytes={} nlist={})",
          name, (int64_t)footer.faissHeaderBytes, (int64_t)footer.nlist,
          (int64_t)meta.faissHeaderBytes, (int32_t)meta.nlist));
      }
      if (footer.amplitudeCount != (isRaBitQ() ? 1 : 0)) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' amplitude layout does not match codec", name));
      }
      if (meta.listLayout == VectorAuxMeta::LIST_ROWS_AND_BLOCKS
          ? (size_t)footer.blockBytes != RaBitQBlockLayout((size_t)meta.dims).bytes
            || (size_t)footer.codeSize != RaBitQBlockLayout((size_t)meta.dims).codeBytes + 2 * sizeof(float)
          : footer.blockBytes != 0) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' list blocks do not match its list layout", name));
      }
      const int64_t* sizes = (const int64_t*)(head + footer.sizesOffset());
      assert(((uintptr_t)sizes % 8) == 0);
      auto newLists = std::make_unique<OverlayInvertedLists>(footer, sizes, *file, directBase, name);

      BufferIOReader io(head, (size_t)footer.faissHeaderBytes);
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
        if (footer.blockBytes != 0 && rq->rabitq.nb_bits != 1) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: aux '{}' has list blocks for {}-bit codes", name, rq->rabitq.nb_bits));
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
      if ((int64_t)ivf->code_size != footer.codeSize || ivf->ntotal != footer.ntotal) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' lists footer (nlist={} codeSize={} ntotal={}) "
          "does not match index header (nlist={} codeSize={} ntotal={})",
          name, (int64_t)footer.nlist, (int64_t)footer.codeSize, (int64_t)footer.ntotal,
          ivf->nlist, ivf->code_size, ivf->ntotal));
      }

      if (auto* pq = dynamic_cast<faiss::IndexIVFPQ*>(idx.get())) {
        pq->use_precomputed_table = -1;
        if (usePrecomputedTable(pq->metric_type, pq->by_residual,
                                pq->nlist, pq->pq.M, pq->pq.ksub, pq->ntotal, pq->d)) {
          pq->use_precomputed_table = 1;
          pq->precompute_table();
        }
      }
      auto checked = std::make_unique<std::atomic<uint64_t>[]>(((size_t)footer.nlist + 63) / 64);
      // Drops the empty ArrayInvertedLists the header deserialized with; the
      // index does not own the overlay lists (this reader does).
      ivf->replace_invlists(newLists.get(), /*own=*/false);
      lists = std::move(newLists);
      faissIndex = std::move(idx);
      rotation = std::move(rot);
      checkedAmplitudes = std::move(checked);
    });
    loaded.store(true, std::memory_order_release);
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
      file(std::move(file)), meta(meta), segment(segment) {
    decoding([this] {
      uint64_t size = this->file->size();
      if (headBytes() > size || size - headBytes() < sizeof(VectorAuxListsFooter)) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' file of {} bytes cannot hold its {}-byte header, list sizes and footer",
          this->name, size, headBytes()));
      }
    });
    auto whole = ReadPart::wholeFile(*this->file, PartKind::VECTORS);
    if (whole.directlyMapped()) directBase = directReads.scope.pin(whole.whole()).data();
  }

  /// Loads every unloaded reader of `readers`: direct images in place, cached
  /// images in one ReadRound over all of them (the FAISS header and list sizes
  /// of each, and its footer), released once decoded. Rethrows the first
  /// failure after the others are loaded; a failed reader stays unloaded, so
  /// the next load retries it.
  static void load(std::span<const VectorAuxReader* const> readers) {
    std::exception_ptr failure;
    auto attempt = [&](auto&& step) {
      try {
        step();
      } catch (...) {
        if (!failure) failure = std::current_exception();
      }
    };
    std::vector<const VectorAuxReader*> cold;
    for (const auto* reader : readers) {
      if (reader == nullptr || reader->loaded.load(std::memory_order_acquire)) continue;
      if (reader->directBase) {
        attempt([&] {
          reader->decode(reader->directBase, reader->directBase + reader->file->size() - sizeof(VectorAuxListsFooter));
        });
      } else if (std::find(cold.begin(), cold.end(), reader) == cold.end()) {
        cold.push_back(reader);
      }
    }
    if (!cold.empty()) {
      OperationReadScope staging;
      std::vector<std::pair<const char*, const char*>> views(cold.size(), {nullptr, nullptr});
      {
        ReadRound round(staging.scope);
        std::vector<size_t> slots;
        slots.reserve(2 * cold.size());
        for (const auto* reader : cold) {
          slots.push_back(round.require(reader->headRange()));
          slots.push_back(round.require(reader->footerRange()));
        }
        round.submit();
        round.wait();
        for (size_t i = 0; i < cold.size(); i++) {
          size_t head = slots[2 * i], tail = slots[2 * i + 1];
          if (!round.ok(head)) attempt([&] { std::rethrow_exception(round.error(head)); });
          else if (!round.ok(tail)) attempt([&] { std::rethrow_exception(round.error(tail)); });
          else views[i] = {round.view(head).data(), round.view(tail).data()};
        }
        round.adopt();
      }
      for (size_t i = 0; i < cold.size(); i++) {
        if (views[i].first) attempt([&] { cold[i]->decode(views[i].first, views[i].second); });
      }
    }
    if (failure) std::rethrow_exception(failure);
  }

  bool isLoaded() const noexcept { return loaded.load(std::memory_order_acquire); }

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
  /// The overlay's lists also hold their rows in RaBitQBlockLayout.
  bool hasBlockLists() const noexcept { return meta.listLayout == VectorAuxMeta::LIST_ROWS_AND_BLOCKS; }
  int32_t getNList() const noexcept { return meta.nlist; }
  int32_t getPqM() const noexcept { return meta.pqM; }
  int32_t getPqBits() const noexcept { return meta.pqBits; }
  int32_t getRaBitQBits() const noexcept { return meta.rabitqBits; }
  bool scoresAreExact() const noexcept { return false; }

  /// The rotation queries must pass through before reaching getFaissIndex()
  /// (ENGINE_IVFRABITQ), or null.  Valid after getFaissIndex().
  const VectorRotation* getRotation() const noexcept { return rotation.get(); }
  /// The file-backed inverted lists behind getFaissIndex().
  const OverlayInvertedLists& getLists() const { getFaissIndex(); return *lists; }

  /// A RaBitQ list's amplitudes, validated (finite, non-negative) on the
  /// list's first use. Invalid ones are the segment's corruption, when the
  /// overlay belongs to one. Thread-safe.
  const float* amplitudes(size_t listNo, const OverlayInvertedLists::List& list) const {
    auto& word = checkedAmplitudes[listNo >> 6];
    uint64_t bit = (uint64_t)1 << (listNo & 63);
    if (!(word.load(std::memory_order_relaxed) & bit)) {
      for (size_t i = 0; i < list.count; i++) {
        float value = list.amplitudes[i];
        if (!std::isfinite(value) || value < 0) {
          decoding([&] {
            throw std::runtime_error(std::format(
              "VectorAuxReader: aux '{}' list {} has an invalid RaBitQ amplitude", name, listNo));
          });
        }
      }
      word.fetch_or(bit, std::memory_order_relaxed);
    }
    return list.amplitudes;
  }

  // Search-time entry point: the IVF index (for ENGINE_IVFRABITQ, the index
  // behind the rotation; see getRotation), loaded on first use if load() did
  // not load it. faiss::Index::search is thread-safe for concurrent readers
  // after construction.
  faiss::Index* getFaissIndex() const {
    if (!isLoaded()) {
      const VectorAuxReader* self = this;
      load(std::span(&self, 1));
    }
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

  /// Opens the reader over the entry's file, already open. Reads nothing.
  /// With `segment`, invalid bytes (the metadata now; the footer, list sizes
  /// and FAISS header at load; an amplitude at its list's first scan) are
  /// reported as that segment's SegmentCorruptError, a version mismatch of
  /// the metadata or the footer included.
  static std::shared_ptr<VectorAuxReader> open(std::shared_ptr<InputFile> file,
                                               const luxir::api::AuxIndexInfo& info,
                                               std::string_view segment = {}) {
    if (info.files.size() != 1) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: expected 1 file, got {} for aux '{}'",
        info.files.size(), info.name));
    }
    VectorAuxMeta meta;
    decodingFor(segment, info.name, [&] {
      meta = VectorAuxMeta::fromBytes(std::string_view((const char*)info.opaque_meta.data(), info.opaque_meta.size()), info.name);
    });

    // Residency rule: index data must NOT be force-resident.  IVF/IVF+PQ list
    // payloads are read per scan (OverlayInvertedLists, see
    // VectorAuxListsFooter); only the small routing model (centroids + PQ
    // codebooks) is deserialized into RAM.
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
  /// faiss::IOReader backed by a contiguous in-memory buffer (the FAISS
  /// header's bytes, read by load()).  faiss::read_index copies what it needs
  /// into the returned Index, so the buffer doesn't need to outlive the call.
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
