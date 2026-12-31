// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <boost/unordered/unordered_flat_map.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "IntColWriter.h"
#include "PostingsWriter.h"
#include "StoredFieldIds.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/StrRef.h"
#include "luxir/util/encoding.h"

namespace luxir {

// Segment-level writer for stored fields
//
// Accumulates raw field values per document into whole-doc chunks, compresses
// them with the resource's codec (LZ4 by default, or ZSTD) once a chunk reaches
// its uncompressed byte target or doc cap (16KB / 128 docs by default, see
// StoredChunkFormat), and records two monotonic columns so the reader can
// locate the chunk for any docID:
//   - chunk->firstDocID      (mono, numChunks entries)
//                              Readers find the chunk for a target docID by
//                              binary-searching this column for the largest
//                              chunkNum whose firstDocID <= target.
//   - chunk->fileOffset      (mono2, numChunks+1 entries; last entry is the
//                              end of the chunks region and acts as a sentinel
//                              so the reader can compute every chunk's size)
//
// On-disk chunks file layout:
//   <chunk 0: [int32 uncompressedSize][compressed bytes]>
//   <chunk 1: ...>
//   ...
//   <optional compression dictionary>
//   <[varint numFields] then numFields PackedTerms (field names keyed by
//    segment-local stored-field id). If source-backed, [varint numSourceBacked]
//    and that many varint field ids follow.>
//
// A source-backed field (see markSourceBacked) is left out of a doc whose
// _source_ record holds its value as indexed; a reader finds it there.
//
// The field record carries the codec and chunk limits for merge admission.
// The writer pins an optional prepared ZSTD dictionary and uses it from the
// first chunk.
// A dirty chunk was sealed before reaching either limit (a segment's last
// chunk, or the chunk pending before a merge appended copied chunks); copied
// chunks carry their source's count.  Merges recompress a source with too many
// (see tooDirty) so small flushes do not keep their small chunks forever.
//
// Uncompressed chunk body (after decompression):
//   - an array of numDocs int32 byte offsets, one per doc, giving the doc's
//     start position within the decompressed buffer.  numDocs is not stored
//     here; the reader computes it from the mono column as
//     firstDocCol[chunkNum+1] - firstDocCol[chunkNum] (or
//     maxDoc - firstDocCol[chunkNum] for the last chunk).
//   - then the per-doc content, concatenated.
// Per-doc content:
//   [varint numFieldsInDoc]
//   repeated numFieldsInDoc times:
//     [varint fieldId][varint numValues]
//     repeated numValues times:
//       [varint length][length bytes]
//
// Empty docs (docs with no stored fields) are encoded as a single varint 0 so
// that the per-chunk doc sequence is always contiguous.  This keeps reader
// lookups simple: find chunk by interpolating the first-doc column, then
// numFieldsInDoc=0 means "nothing stored for this doc".
class StoredFieldsWriter {
private:
  PostingsWriter& postingsWriter;
  StoredChunkFormat format_;
  OutputStreamPtr chunkOutput;

  // field name -> segment-local stored-field id (transparent lookup avoids
  // materializing a std::string per addValue call).
  boost::unordered_flat_map<std::string, uint32_t,
                            PackedTermHash, PackedTermEqual> fieldNameToId;
  // Indexed by stored-field id. Empty for a shared id this segment does not use.
  std::vector<PackedTerm> fieldNames;
  std::shared_ptr<StoredFieldIds> sharedIds;
  // Fields whose values may live in the docs' source instead, resolved to ids
  // at finish() so that merges can adopt a source's field table first.
  std::vector<std::string> sourceBackedNames;

  // Currently-accumulating doc state.
  int32_t currentDoc = -1;
  int32_t currentDocFieldCount = 0;
  std::string currentDocContent;

  // lastFinalizedDoc is the highest docID that has been written into the
  // chunk (or -1 initially).  Used for empty-doc padding.
  int32_t lastFinalizedDoc = -1;

  // Current chunk state.
  std::string chunkBody;  // concatenated doc content (offsets array prepended at flush time)
  std::vector<int32_t> chunkDocOffsets;  // start offset of each doc within chunkBody
  int32_t chunkFirstDoc = -1;

  struct DirectoryColumns {
    PostingsWriter& writer;
    int64_t charged = 0;
    OutputStreamPtr docsOut, offsetsOut;
    MonoWriter docs, offsets;

    explicit DirectoryColumns(PostingsWriter& pw)
        : writer(pw), docsOut(pw.getOutputStream()), offsetsOut(pw.getOutputStream()),
          docs(pw.pool, *docsOut), offsets(pw.pool, *offsetsOut) { account(); }

    void account() {
      int64_t actual = (int64_t)(docs.ramBytes() + offsets.ramBytes());
      if (actual != charged) writer.accountRam(actual - charged);
      charged = actual;
    }

    ~DirectoryColumns() { writer.accountRam(-charged); }
  };
  std::optional<DirectoryColumns> directory;
  int32_t numChunks = 0;
  int64_t maxChunkBytes = 0;
  int32_t numDirtyChunks = 0;

  // Reusable scratch buffers (avoid per-chunk reallocation).
  std::string uncompressedScratch;
  std::vector<char> compressScratch;
  StoredChunkCompressor compressor;

public:
  // The caller resolves the format from the schema's StoredFieldType.
  explicit StoredFieldsWriter(PostingsWriter& pw,
                              const StoredChunkFormat& format = {},
                              std::shared_ptr<const StoredCompressionDictionary> dictionary = {},
                              std::shared_ptr<StoredFieldIds> sharedIds = {})
    : postingsWriter(pw), format_(format), sharedIds(std::move(sharedIds)),
      compressor(dictionary)
  {
    if (dictionary && !dictionary->matches(format)) {
      throw std::invalid_argument("stored fields: dictionary compression parameters do not match format");
    }
    chunkOutput = postingsWriter.getOutputStream();
  }

  const StoredChunkFormat& format() const { return format_; }

  // Append one value for (docID, fieldName).  docID must be non-decreasing
  // across calls; values for the same doc can be emitted across multiple
  // addValue calls (one per field or repeated for multi-valued; use addValues
  // to emit a multi-valued field in a single call).
  void addValue(int32_t docID, std::string_view fieldName, std::string_view value) {
    transitionToDoc(docID);
    uint32_t fid = getOrAssignFieldId(fieldName);
    writeFieldHeader(fid, 1);
    writeValue(value);
  }

  // Append multiple values for (docID, fieldName).  Use for multi-valued fields.
  void addValues(int32_t docID, std::string_view fieldName, std::span<const std::string_view> values) {
    transitionToDoc(docID);
    uint32_t fid = getOrAssignFieldId(fieldName);
    writeFieldHeader(fid, (uint32_t)values.size());
    for (const auto& v : values) {
      writeValue(v);
    }
  }

  void addValues(int32_t docID, std::string_view fieldName, std::span<const std::string* const> values) {
    transitionToDoc(docID);
    uint32_t fid = getOrAssignFieldId(fieldName);
    writeFieldHeader(fid, (uint32_t)values.size());
    for (const auto* v : values) {
      writeValue(*v);
    }
  }

  // List fieldName as source-backed: docs whose _source_ record holds their
  // field values (source::holdsFieldValues) leave its values out.
  void markSourceBacked(std::string_view fieldName) {
    if (std::ranges::find(sourceBackedNames, fieldName) == sourceBackedNames.end()) {
      sourceBackedNames.emplace_back(fieldName);
    }
  }
  std::span<const std::string> sourceBacked() const { return sourceBackedNames; }
  // Merge a whole encoded document. Field IDs are source-local; the encoded
  // value count, lengths and bytes following each ID can be copied together.
  void addEncodedDoc(int32_t dest, std::string_view doc, std::span<const PackedTerm> names) {
    InputStream input(doc.data(), doc.data() + doc.size());
    uint32_t fields = input.checkedVint();
    if (fields) transitionToDoc(dest);
    for (uint32_t i = 0; i < fields; ++i) {
      auto id = input.checkedVint();
      if (id >= names.size()) throw SegmentCorruptError("invalid stored field ID");
      auto start = input.ptr();
      uint32_t count = input.checkedVint();
      for (uint32_t j = 0; j < count; ++j) {
        auto size = input.checkedVint();
        if (size > input.left()) throw SegmentCorruptError("invalid stored value length");
        input.skip(size);
      }
      appendVint(currentDocContent, getOrAssignFieldId((std::string_view)names[id]));
      currentDocContent.append(start, (size_t)(input.ptr() - start));
      ++currentDocFieldCount;
    }
    if (input.left()) throw SegmentCorruptError("invalid stored document length");
  }

  // The input and output have identical field IDs. Copy the framed body,
  // including the empty-document encoding, into the accumulating chunk.
  void addEncodedDoc(int32_t dest, std::string_view doc) {
    if (currentDoc >= 0) finalizeCurrentDoc();
    while (lastFinalizedDoc + 1 < dest) appendEmptyDoc(lastFinalizedDoc + 1);
    assert(lastFinalizedDoc + 1 == dest && !doc.empty());
    if (chunkFirstDoc < 0) chunkFirstDoc = dest;
    chunkDocOffsets.push_back((int32_t)chunkBody.size());
    chunkBody.append(doc);
    lastFinalizedDoc = dest;
    maybeFlushChunk();
  }

  // Finalize: close the pending doc, pad any skipped docs up to maxDoc with
  // empty entries, flush the last chunk, write metadata and monotonic columns,
  // and return the stored resource. No resource is produced if no field was
  // added or adopted.
  [[nodiscard]] std::optional<field_parts::Stored> finish(int32_t maxDoc) {
    std::vector<uint32_t> sourceBackedIds;
    sourceBackedIds.reserve(sourceBackedNames.size());
    for (const auto& name : sourceBackedNames) sourceBackedIds.push_back(getOrAssignFieldId(name));
    std::ranges::sort(sourceBackedIds);
    // No fields were added or adopted from a merge source.
    if (fieldNames.empty()) {
      postingsWriter.finishStream(std::move(chunkOutput));
      return {};
    }
    if (currentDoc >= 0) {
      finalizeCurrentDoc();
    }
    // Pad trailing docs so the chunk sequence covers [0, maxDoc).
    for (int32_t d = lastFinalizedDoc + 1; d < maxDoc; d++) {
      appendEmptyDoc(d);
    }
    if (!chunkDocOffsets.empty()) {
      flushChunk();
      numDirtyChunks++;
    }
    assert(numChunks > 0);

    // The chunk offset index ends with the end of the chunks region.
    int64_t chunksRegionEnd = (int64_t)chunkOutput.pos();

    auto dictionary = compressor.dictionary();
    chunkOutput->write(dictionary.data(), dictionary.size());
    auto namesStart = chunkOutput.pos();
    chunkOutput->writeVint((uint32_t)fieldNames.size());
    for (const auto& name : fieldNames) {
      chunkOutput->writePackedTerm(name);
    }
    if (!sourceBackedIds.empty()) {
      chunkOutput->writeVint((uint32_t)sourceBackedIds.size());
      for (uint32_t id : sourceBackedIds) chunkOutput->writeVint(id);
    }

    auto namesBytes = chunkOutput.pos() - namesStart;
    auto slice = postingsWriter.finishStream(std::move(chunkOutput));
    directory->offsets.addInt64(chunksRegionEnd);
    auto firstDocs = directory->docs.finish(postingsWriter, std::move(directory->docsOut));
    auto chunkOffsets = directory->offsets.finish(postingsWriter, std::move(directory->offsetsOut));
    directory->account();
    size_t bytes = (size_t)directory->charged;
    Signal::emit("storedDirectoryFinished", &numChunks, &bytes);
    directory.reset();
    return field_parts::Stored{numChunks, numDirtyChunks, maxChunkBytes,
        format_.codec, !sourceBackedIds.empty(), format_.chunkTarget, format_.maxDocsPerChunk, slice.location,
        chunksRegionEnd, dictionary.size(), namesBytes, firstDocs, chunkOffsets};
  }

  static size_t directoryWorkspaceBytes(int32_t maxChunks) {
    return MonoWriter::workspaceBytes(maxChunks) + MonoWriter::workspaceBytes((int64_t)maxChunks + 1);
  }

  // Repack sources above 1% dirty chunks. Re-added docs pack with their
  // neighbors, but a raw-copy boundary can seal another partial chunk and
  // copied chunks retain inherited dirt. This is an amortization rule, not
  // a strict output bound: each partial chunk a merge leaves costs about 100
  // chunks of later recompression when its segment crosses 1%. A source with
  // fewer than 100 chunks is repacked only if it has any dirt.
  static bool tooDirty(int32_t numChunks, int32_t numDirtyChunks) {
    return (int64_t)numDirtyChunks * 100 > (int64_t)numChunks;
  }

  // --- Verbatim chunk-copy support (merges) -------------------------------
  //
  // Compressed chunk bodies are position-independent (doc offsets are
  // chunk-relative) but reference the segment-local field-id table, so a
  // source segment's chunks may be appended verbatim only when its table maps
  // identically into this writer's, and only when the source was written with
  // the same codec and chunk limits (StoredChunkFormat::sameLayout) and the
  // same dictionary, so the output stays uniform.  A merge of such a
  // no-deletions source calls:
  //   0. tooDirty(source counts)        - true means re-add doc by doc
  //      canCopyChunks(source)          - false means re-add doc by doc
  //   1. adoptFieldTable(source names)  - false means re-add doc by doc
  //   2. appendRawChunkRegion(...)      - seal/pad, bulk-copy chunks and rebase the directory

  // Can chunks written in srcFormat with srcDictionary be copied into this
  // writer? Empty dictionaries compare equal regardless of training policy.
  bool canCopyChunks(const StoredChunkFormat& srcFormat, std::string_view srcDictionary) const {
    return srcFormat.sameLayout(format_) && srcDictionary == compressor.dictionary();
  }

  size_t fieldCount() const { return fieldNameToId.size(); }

  bool containsFieldTable(std::span<const PackedTerm> names) const {
    for (size_t i = 0; i < names.size(); ++i)
      if (!names[i].empty() && (!hasFieldId(i) || fieldNames[i] != names[i])) return false;
    return true;
  }

  // Adopt the source's field-id table: no id may have different names, and no
  // name different ids. Returns false (table unchanged) otherwise.
  bool adoptFieldTable(std::span<const PackedTerm> names) {
    for (size_t i = 0; i < names.size(); ++i) {
      if (names[i].empty()) continue;
      if (hasFieldId(i)) {
        if (fieldNames[i] != names[i]) return false;
      } else if (fieldNameToId.contains(std::string_view(names[i]))) return false;
    }
    for (size_t i = 0; i < names.size(); ++i)
      if (!names[i].empty() && !hasFieldId(i)) setFieldId((uint32_t)i, std::string_view(names[i]));
    return true;
  }

  // Seal any partially accumulated chunk and pad empty docs so the written
  // chunk sequence covers exactly [0, nextDoc).
  void alignForRawAppend(int32_t nextDoc) {
    if (currentDoc >= 0) {
      finalizeCurrentDoc();
    }
    for (int32_t d = lastFinalizedDoc + 1; d < nextDoc; d++) {
      appendEmptyDoc(d);
    }
    if (!chunkDocOffsets.empty()) {
      flushChunk();
      numDirtyChunks++;
    }
    assert(lastFinalizedDoc == nextDoc - 1);
  }

  void appendRawChunkRegion(int32_t dest, const StoredFieldsReader& source, int32_t first, int32_t end) {
    assert(first < end);
    alignForRawAppend(dest);
    int32_t docBase = dest - source.chunkDocBoundary(first);
    int64_t base = (int64_t)chunkOutput.pos();
    auto [largest, dirty] = source.visitCompressedChunks(first, end, [&](int64_t firstDoc, int64_t offset) {
      addChunk(docBase + (int32_t)firstDoc, base + offset);
    }, [&](const char* bytes, size_t n) { chunkOutput->write(bytes, n); });
    maxChunkBytes = std::max(maxChunkBytes, largest);
    numDirtyChunks += dirty;
    lastFinalizedDoc = docBase + source.chunkDocBoundary(end) - 1;
  }

private:
  void addChunk(int32_t first, int64_t offset) {
    if (!directory) directory.emplace(postingsWriter);
    directory->docs.addInt64(first);
    directory->offsets.addInt64(offset);
    directory->account();
    ++numChunks;
  }

  void transitionToDoc(int32_t docID) {
    assert(docID >= 0);
    assert(docID >= currentDoc);
    if (docID == currentDoc) return;
    if (currentDoc >= 0) {
      finalizeCurrentDoc();
    }
    // Pad skipped docs (no stored fields) between the previous finalized doc and this one.
    for (int32_t d = lastFinalizedDoc + 1; d < docID; d++) {
      appendEmptyDoc(d);
    }
    currentDoc = docID;
    currentDocFieldCount = 0;
    currentDocContent.clear();
  }

  uint32_t getOrAssignFieldId(std::string_view fieldName) {
    auto it = fieldNameToId.find(fieldName);
    if (it != fieldNameToId.end()) {
      return it->second;
    }
    auto shared = sharedIds ? sharedIds->idOf(fieldName) : std::nullopt;
    // Another name can hold the id if this segment copied an older numbering.
    uint32_t id = shared && !hasFieldId(*shared) ? *shared
        : (uint32_t)std::max(fieldNames.size(), sharedIds && !shared ? (size_t)StoredFieldIds::LIMIT : 0);
    setFieldId(id, fieldName);
    return id;
  }

  bool hasFieldId(size_t id) const { return id < fieldNames.size() && !fieldNames[id].empty(); }

  void setFieldId(uint32_t id, std::string_view name) {
    assert(!name.empty());  // marks an unused id
    if (id >= fieldNames.size()) fieldNames.resize((size_t)id + 1, postingsWriter.copyTerm({}));
    fieldNames[id] = postingsWriter.copyTerm(name);
    fieldNameToId.emplace(std::string(name), id);
  }

  void writeFieldHeader(uint32_t fid, uint32_t numValues) {
    appendVint(currentDocContent, fid);
    appendVint(currentDocContent, numValues);
    currentDocFieldCount++;
  }

  void writeValue(std::string_view value) {
    appendVint(currentDocContent, (uint32_t)value.size());
    currentDocContent.append(value.data(), value.size());
  }

  void finalizeCurrentDoc() {
    assert(currentDoc >= 0);
    if (chunkFirstDoc < 0) {
      chunkFirstDoc = currentDoc;
    }
    chunkDocOffsets.push_back((int32_t)chunkBody.size());
    appendVint(chunkBody, (uint32_t)currentDocFieldCount);
    chunkBody.append(currentDocContent);
    lastFinalizedDoc = currentDoc;
    currentDoc = -1;
    currentDocFieldCount = 0;
    currentDocContent.clear();

    maybeFlushChunk();
  }

  void appendEmptyDoc(int32_t docID) {
    if (chunkFirstDoc < 0) {
      chunkFirstDoc = docID;
    }
    chunkDocOffsets.push_back((int32_t)chunkBody.size());
    appendVint(chunkBody, 0);  // numFields = 0
    lastFinalizedDoc = docID;
    maybeFlushChunk();
  }

  void maybeFlushChunk() {
    size_t uncompressedSize = chunkDocOffsets.size() * sizeof(int32_t) + chunkBody.size();
    if (uncompressedSize >= format_.chunkTarget
        || chunkDocOffsets.size() >= format_.maxDocsPerChunk) {
      flushChunk();
    }
  }

  void flushChunk() {
    assert(!chunkDocOffsets.empty());
    int32_t numDocs = (int32_t)chunkDocOffsets.size();
    int32_t offsetsArraySize = numDocs * (int32_t)sizeof(int32_t);

    // Assemble uncompressed buffer.  Doc offsets are stored relative to the
    // start of the uncompressed buffer so a reader can index directly.
    uncompressedScratch.clear();
    uncompressedScratch.reserve((size_t)offsetsArraySize + chunkBody.size());
    for (int32_t off : chunkDocOffsets) {
      int32_t adjusted = off + offsetsArraySize;
      uncompressedScratch.append((const char*)&adjusted, sizeof(int32_t));
    }
    uncompressedScratch.append(chunkBody);

    maxChunkBytes = std::max(maxChunkBytes, (int64_t)uncompressedScratch.size());
    writeChunk(chunkFirstDoc, uncompressedScratch);

    chunkDocOffsets.clear();
    chunkBody.clear();
    chunkFirstDoc = -1;
  }

  void writeChunk(int32_t firstDoc, std::string_view uncompressed) {
    size_t compressedSize = compressor.compress(format_, uncompressed, compressScratch);

    addChunk(firstDoc, (int64_t)chunkOutput.pos());

    chunkOutput->writeInt((int32_t)uncompressed.size());
    chunkOutput->write(compressScratch.data(), compressedSize);
  }

  static void appendVint(std::string& dest, uint32_t val) {
    while (val > 0x7f) {
      dest.push_back((char)(val | 0x80));
      val >>= 7;
    }
    dest.push_back((char)val);
  }
};

}  // namespace luxir
