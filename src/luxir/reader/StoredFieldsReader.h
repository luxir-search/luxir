// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/SegmentCore.h"
#include <cstring>
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/util/Signal.h"
#include "luxir/util/screaming.h"
#include <memory>
#include <string_view>
#include <vector>

#include "IntColReader.h"
#include "Postings.h"
#include "PostingsReader.h"
#include "StoredChunkCodec.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/StrRef.h"

namespace luxir {

struct StoredChunkRoute {
  int32_t number = -1;
  int32_t firstDoc = 0;
  int32_t endDoc = 0;
};

class StoredChunkDirectory {
  const field_parts::Stored* stored = nullptr;
  int32_t maxdoc = 0;
  MonoReader firstDocs;
  MonoReader offsets;

  int64_t findChunk(int32_t doc, int64_t& first) const {
    // Interpolation usually lands at or next to the chunk on direct readers.
    int64_t guess = (int64_t)doc * numChunks() / maxdoc;
    // With doc in [0, maxdoc), interpolation stays within the full-width chunk count.
    assert(guess >= 0 && guess < numChunks());
    first = firstDocs.valueAt(guess);
    if (first <= doc) {
      while (guess + 1 < numChunks()) {
        int64_t next = firstDocs.valueAt(guess + 1);
        if (next > doc) break;
        ++guess;
        first = next;
      }
    } else {
      do {
        if (guess == 0) [[unlikely]] throw std::out_of_range("stored fields: first chunk does not cover doc");
        first = firstDocs.valueAt(--guess);
      } while (first > doc);
    }
    return guess;
  }

  StoredChunkRoute interval(int64_t chunk, int64_t firstDoc) const {
    int64_t end = chunk + 1 == numChunks() ? maxdoc : firstDocs.valueAt(chunk + 1);
    if (firstDoc < 0 || end <= firstDoc || end > maxdoc) [[unlikely]] {
      throw std::out_of_range("stored fields: invalid chunk doc interval");
    }
    return {(int32_t)chunk, (int32_t)firstDoc, (int32_t)end};
  }

public:
  StoredChunkDirectory() = default;
  StoredChunkDirectory(const field_parts::Stored& stored, int32_t maxdoc,
                       MonoReader firstDocs, MonoReader offsets, SegmentReadContext context)
      : stored(&stored), maxdoc(maxdoc), firstDocs(firstDocs), offsets(offsets) {
    if (offsets.checkedValueAt(0, context) != 0) context.invalid("first stored chunk does not start at byte zero");
    offsets.requireLast(stored.chunksBytes, context, "last chunk offset differs from the chunks length");
  }

  int32_t numChunks() const { return stored->numChunks; }

  StoredChunkRoute route(int32_t doc) const {
    assert(doc >= 0 && doc < maxdoc && numChunks() > 0);
    int64_t first;
    int64_t chunk = findChunk(doc, first);
    return interval(chunk, first);
  }

  StoredChunkRoute route(int32_t doc, StoredChunkRoute from) const {
    if (doc >= from.firstDoc && doc < from.endDoc) return from;
    auto firstAt = [&](int64_t chunk) {
      if (chunk == numChunks()) return maxdoc;
      Signal::emit("storedDirectoryProbe", (void*)stored);
      return (int32_t)firstDocs.valueAt(chunk);
    };
    int32_t ordinal = doc >= from.endDoc ? from.number + 1 : 0;
    int32_t first = ordinal ? from.endDoc : 0;
    int32_t end = firstAt(ordinal + 1);
    if (doc >= end) {
      int32_t after = (int32_t)screaming::gallopLowerBound(ordinal + 2, numChunks(), doc + 1, firstAt);
      first = after == ordinal + 2 ? end : firstAt(after - 1);
      end = firstAt(after);
      ordinal = after - 1;
    }
    if (doc < first || doc >= end) throw SegmentCorruptError("invalid stored chunk directory");
    return {ordinal, first, end};
  }

  int32_t docBoundary(int32_t i) const {
    if (i == numChunks()) return maxdoc;
    int64_t first = firstDocs.valueAt(i);
    if ((uint64_t)first >= (uint32_t)maxdoc) throw SegmentCorruptError("invalid stored chunk first document");
    return (int32_t)first;
  }
  int64_t byteBoundary(int32_t i) const { return offsets.valueAt(i); }

  StoredChunkRoute at(int64_t chunk) const {
    if (chunk < 0 || chunk >= numChunks()) [[unlikely]] {
      throw std::out_of_range("stored fields: invalid chunk number");
    }
    return interval(chunk, firstDocs.valueAt(chunk));
  }

  std::pair<int64_t, int64_t> extent(int32_t chunk) const {
    if (chunk < 0 || chunk >= numChunks()) [[unlikely]] {
      throw std::out_of_range("stored fields: invalid chunk number");
    }
    auto [start, end] = offsets.valuesAt(chunk + 1);
    if (start < 0 || end <= start || end > stored->chunksBytes) [[unlikely]] {
      throw std::out_of_range("stored fields: invalid chunk offset pair");
    }
    return {start, end};
  }

  void read(std::vector<int64_t>& docs, std::vector<int64_t>& chunks) const {
    docs.resize(numChunks());
    chunks.resize(numChunks());
    firstDocs.readValues(0, docs);
    offsets.readValues(0, chunks);
  }
};

// The encoded document views borrow the caller's decoded scratch.
class DecodedStoredChunk {
  std::string_view bytes;
  int32_t docs = 0;

public:
  template <class Buffer>
  static DecodedStoredChunk decode(std::string_view frame, StoredChunkRoute route, const field_parts::Stored& stored,
                                  const StoredDecompressionDictionary* dictionary,
                                  StoredChunkDecompressor& decompressor, Buffer& scratch) {
    if (frame.size() <= sizeof(int32_t) || route.number < 0 || route.number >= stored.numChunks
        || route.firstDoc < 0 || route.endDoc <= route.firstDoc) [[unlikely]] {
      throw std::out_of_range("stored fields: invalid chunk frame or doc interval");
    }
    int32_t size;
    memcpy(&size, frame.data(), sizeof(size));
    frame.remove_prefix(sizeof(size));
    int32_t count = route.endDoc - route.firstDoc;
    if (size < (int64_t)count * (int64_t)sizeof(int32_t) || size > stored.maxChunkBytes
        || (stored.codec == StoredChunkFormat::LZ4 && frame.size() > INT32_MAX)) [[unlikely]] {
      throw std::out_of_range("stored fields: invalid decoded chunk size");
    }
    scratch.resize((size_t)size);
    decompressor.decompress(stored.codec, dictionary, frame.data(), frame.size(), scratch.data(), scratch.size());
    DecodedStoredChunk decoded;
    decoded.bytes = {scratch.data(), scratch.size()};
    decoded.docs = count;
    return decoded;
  }

  std::string_view doc(int32_t i) const {
    assert(i >= 0 && i < docs);
    const int32_t* offsets = (const int32_t*)bytes.data();
    int32_t start = offsets[i];
    int32_t end = i + 1 < docs ? offsets[i + 1] : (int32_t)bytes.size();
    if (start < (int64_t)docs * (int64_t)sizeof(int32_t) || start >= end || (size_t)end > bytes.size())
      throw SegmentCorruptError("invalid stored body offsets");
    return {bytes.data() + start, (size_t)(end - start)};
  }

  // A field selector can skip values without allocating or materializing their views.
  template <class Scratch, class Select, class Callback>
  bool visit(int32_t i, [[maybe_unused]] size_t fieldCount, Scratch& values, Select&& select, Callback&& callback) const {
    return visitEncoded(doc(i), fieldCount, values, std::forward<Select>(select), std::forward<Callback>(callback));
  }

  template <class Scratch, class Select, class Callback>
  static bool visitEncoded(std::string_view encoded, [[maybe_unused]] size_t fieldCount, Scratch& values,
                           Select&& select, Callback&& callback) {
    const char* p = encoded.data();
    const char* end = p + encoded.size();
    uint32_t fields = InputStream::readVint(p, end);
    bool any = false;
    for (uint32_t field = 0; field < fields; ++field) {
      uint32_t fid = InputStream::readVint(p, end);
      uint32_t count = InputStream::readVint(p, end);
      assert(fid < fieldCount);
      if (!select(fid)) {
        for (uint32_t v = 0; v < count; ++v) {
          uint32_t len = InputStream::readVint(p, end);
          p += len;
        }
        continue;
      }
      values.clear();
      values.reserve(count);
      for (uint32_t v = 0; v < count; ++v) {
        uint32_t len = InputStream::readVint(p, end);
        values.emplace_back(p, len);
        p += len;
      }
      callback(fid, std::span<const std::string_view>(values));
      any = true;
    }
    return any;
  }

  template <class Scratch, class Callback>
  void readDoc(int32_t i, std::span<const PackedTerm> names, Scratch& values, Callback&& callback) const {
    visit(i, names.size(), values, [](uint32_t) { return true; },
          [&](uint32_t fid, auto views) { callback(std::string_view(names[fid]), views); });
  }

  template <class Scratch, class Callback>
  bool readFieldById(int32_t i, int32_t fid, size_t fieldCount, Scratch& values, Callback&& callback) const {
    return visit(i, fieldCount, values, [&](uint32_t field) { return (int32_t)field == fid; },
                 [&](uint32_t, auto views) { callback(views); });
  }
};

///
/// Reader for stored fields written by StoredFieldsWriter.
/// See StoredFieldsWriter.h for the on-disk layout.
///
/// Usage:
///   StoredFieldsReader reader(postingsReader, record);
///   reader.readDoc(docID,
///     [](std::string_view name, std::span<const std::string_view> values) {
///       // receives one callback per field; values has one entry for
///       // single-valued fields and N entries for multi-valued fields
///     });
///
/// Callback-lifetime contract (applies to readDoc, readField, readFieldById):
///   - readDoc also reports engine entries, whose names start with '_' (field
///     names never do, except _version_), such as text fields' position checkpoints
///     (PositionCheckpoints::isEntry); callers that copy every entry keep them.
///   - The fieldName string_view passed to readDoc points into the reader's
///     PostingsReader's cached metadata and is valid for the reader's lifetime. It is
///     safe to keep a copy of the string_view for as long as the reader
///     exists.
///   - The values span (std::span<const std::string_view>) is a view into
///     the reader's internal valueSpanScratch buffer and is only valid for
///     the duration of the current callback invocation.  The next callback
///     (or any subsequent read* call) reuses this buffer.
///   - Each value std::string_view inside the span points into the reader's
///     decompressed chunk buffer, which stays valid for the current
///     readDoc/readField call only.  A subsequent read* call that targets a
///     different chunk will overwrite those bytes.  Callers that need the
///     value beyond the callback must copy into their own storage.
///
/// Not thread-safe.
///
class StoredFieldsReader {
private:
  SegmentCore& core;
  const StoredFieldsMetadata* metadata;
  const field_parts::Stored* stored;  // Resource descriptor in the cached field record.
  const StoredDecompressionDictionary* dictionaryDecoder;
  const char* chunks = nullptr;
  int32_t maxdoc = 0;
  StoredChunkDirectory directory;
  DecodedStoredChunk decoded;

  std::pmr::vector<char> scratch;  // the decompressed chunk
  std::vector<std::string_view> valueSpanScratch;
  StoredChunkRoute cachedRoute;
  StoredChunkDecompressor decompressor;

public:
  // COPY_CHUNKS opens the directories needed for verbatim chunk copying.
  enum class Access { DECOMPRESS, COPY_CHUNKS, STREAM_CHUNKS };

  StoredFieldsReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo, Access access = Access::DECOMPRESS,
                     std::pmr::memory_resource* memory = std::pmr::get_default_resource())
    : core(reader.core()), metadata(reader.openStoredMetadata(fieldInfo)),
      stored(metadata ? reader.fieldInfo(fieldInfo.ordinal)->stored() : nullptr),
      dictionaryDecoder(access != Access::COPY_CHUNKS && metadata
          ? metadata->decompressionDictionary() : nullptr),
      maxdoc(fieldInfo.docsWithField), scratch(memory)
  {
    assert(stored);
    if (access == Access::DECOMPRESS) chunks = reader.core().slice(stored->chunks(), PartKind::STORED).data();

    auto context = segmentReadContext(reader.core(), fieldInfo, stored->chunkOffsets.location.filenum());
    // The chunk index routes a doc to its chunk, so it is metadata.
    auto firstDocs = MonoReader(reader.core(), stored->firstDocs, stored->numChunks, PartKind::STORED_INDEX, context.field);
    auto offsets = MonoReader(reader.core(), stored->chunkOffsets, (int64_t)stored->numChunks + 1, PartKind::STORED_INDEX, context.field);
    auto firstContext = segmentReadContext(core, fieldInfo, stored->firstDocs.location.filenum());
    if (firstDocs.checkedValueAt(0, firstContext) != 0) firstContext.invalid("first stored chunk does not start at document zero");
    directory = StoredChunkDirectory(*stored, maxdoc, firstDocs, offsets, context);
  }

  // Invokes callback once for each stored-field entry on docID:
  //
  //   callback(std::string_view fieldName,
  //            std::span<const std::string_view> values)
  //
  // fieldName is the stored field's name and is valid for the reader's
  // lifetime.  values holds one entry for single-valued fields and N
  // entries for multi-valued fields; the span and each string_view inside
  // it are only valid during the callback (see the class-level lifetime
  // contract).  Docs with nothing stored produce no callbacks.
  template <class Callback>
  void readDoc(int32_t docID, Callback&& callback) {
    auto route = chunkForDoc(docID);
    decoded.readDoc(docID - route.firstDoc, fieldNames(), valueSpanScratch, std::forward<Callback>(callback));
  }

  template <class Callback>
  static void decodeDoc(std::string_view encoded, std::span<const PackedTerm> names,
                        std::vector<std::string_view>& values, Callback&& callback) {
    DecodedStoredChunk::visitEncoded(encoded, names.size(), values, [](uint32_t) { return true; },
        [&](uint32_t fid, auto views) { callback(std::string_view(names[fid]), views); });
  }

  // Returns the segment-local field id for fieldName, or -1 if this
  // resource has no entries for that field.  Callers iterating over many
  // docs should resolve the fid once and use readFieldById to avoid a
  // per-call linear scan over the field table.
  int32_t fieldId(std::string_view fieldName) const {
    return metadata->fieldId(fieldName);
  }

  // Does this resource contain any entries for fieldName?
  bool hasField(std::string_view fieldName) const {
    return fieldId(fieldName) >= 0;
  }

  // Read only the entries for fieldName in docID.  See readFieldById for
  // the callback signature and semantics; this overload resolves the fid
  // by name on every call. Use readFieldById in hot loops to avoid the
  // per-call linear scan over the field table.
  template <class Callback>
  bool readField(int32_t docID, std::string_view fieldName, Callback&& callback) {
    int32_t targetFid = fieldId(fieldName);
    if (targetFid < 0) return false;
    return readFieldById(docID, targetFid, std::forward<Callback>(callback));
  }

  // Read only the entries for field `targetFid` in docID, invoking:
  //
  //   callback(std::span<const std::string_view> values)
  //
  // once for each entry.  A field can appear multiple times in one doc
  // (one callback per entry, matching the grouping produced by the
  // writer); most callers just see a single invocation.  The values span
  // and the string_views inside it are only valid during the callback
  // (see the class-level lifetime contract).  Returns true if at least
  // one entry was found.  Skips non-matching fields without materializing
  // value views - cheap to call even on docs with many stored fields.
  template <class Callback>
  bool readFieldById(int32_t docID, int32_t targetFid, Callback&& callback) {
    assert(targetFid >= 0 && (size_t)targetFid < fieldNames().size());
    auto route = chunkForDoc(docID);
    return decoded.readFieldById(docID - route.firstDoc, targetFid, fieldNames().size(),
                                 valueSpanScratch, std::forward<Callback>(callback));
  }

  int32_t numChunks() const { return stored->numChunks; }

  // Whether a doc without values for field `fid` may hold them in its
  // _source_ record (see StoredFieldsWriter::markSourceBacked).
  bool sourceBacked(int32_t fid) const { return fid >= 0 && metadata->sourceBacked((size_t)fid); }
  // The names of every source-backed field.
  template <class Callback>
  void forEachSourceBacked(Callback&& callback) const {
    auto names = metadata->fieldNames();
    for (size_t i = 0; i < names.size(); i++) {
      if (metadata->sourceBacked(i)) callback(std::string_view(names[i]));
    }
  }

  // Encoded document views borrow the one decompressed chunk. Returning false
  // from the callback stops the visit; views expire on the next chunk read.
  template <class Callback>
  void readChunkDocs(int32_t chunkNum, Callback&& callback) {
    auto route = directory.at(chunkNum);
    decompressChunk(route);
    for (int32_t doc = route.firstDoc; doc < route.endDoc; doc++) {
      if (!callback(doc, decoded.doc(doc - route.firstDoc))) return;
    }
  }

  int32_t maxDoc() const { return maxdoc; }
  int64_t maxChunkBytes() const { return stored->maxChunkBytes; }
  // Chunks sealed before reaching the chunk limits (see StoredFieldsWriter).
  int32_t numDirtyChunks() const { return stored->numDirtyChunks; }
  // Codec and chunk limits this resource was written with.
  StoredChunkFormat format() const { return stored->format(); }
  // The trained ZSTD dictionary every chunk was compressed with, or empty.
  // The view stays valid for as long as the PostingsReader is alive.
  std::string_view dictionary() const {
    return metadata->dictionary();
  }

  // Every field name this resource holds, in segment-local field-id order.
  // The views point into the resource's metadata in the segment file, so they
  // stay valid for as long as the PostingsReader this reader was opened on is
  // alive - beyond this reader object itself.  Merges also use this table to
  // decide whether compressed chunk bodies (which reference these ids) can be
  // copied verbatim.
  std::span<const PackedTerm> fieldNames() const { return metadata->fieldNames(); }

  // Compressed bytes of the chunk with this document. Reads only the directory.
  int64_t chunkBytes(int32_t doc) const {
    auto [start, end] = directory.extent(directory.route(doc, cachedRoute).number);
    return end - start;
  }

  int32_t chunkDocBoundary(int32_t i) const { return directory.docBoundary(i); }
  int64_t chunkByteBoundary(int32_t i) const { return directory.byteBoundary(i); }

  std::string_view encodedDoc(int32_t doc) {
    auto route = chunkForDoc(doc);
    return decoded.doc(doc - route.firstDoc);
  }

  // Directory and body advance together. If a size prefix straddles a window,
  // leave its first bytes for the next window. The consumer sees every byte once.
  std::pair<int64_t, int32_t> visitCompressedChunks(int32_t first, int32_t end, auto visitChunk, auto consume) const {
    constexpr int64_t window = 64 << 10;
    auto region = core.part(stored->chunks(), PartKind::STORED);
    int64_t begin = chunkByteBoundary(first), limit = chunkByteBoundary(end);
    if (begin < 0 || limit <= begin || limit > stored->chunksBytes)
      throw SegmentCorruptError("invalid stored chunk range");
    int64_t largest = 0;
    int32_t dirty = 0;
    int32_t chunk = first, firstDoc = chunkDocBoundary(first);
    int64_t next = begin;
    if (first == 0 && end == numChunks()) {
      // The source header already covers exactly these chunks. Copy its
      // directory once and keep the compressed slices opaque.
      visitChunkDirectory(visitChunk);
      largest = maxChunkBytes();
      dirty = numDirtyChunks();
      chunk = end;
      next = limit;
    }
    for (int64_t offset = begin; offset < limit;) {
      OperationReadScope copy;
      auto n = std::min(window, limit - offset);
      auto bytes = copy.scope.pin(region.subrange(offset, n));
      while (chunk < end && next < offset + n) {
        if (offset + n - next < (int64_t)sizeof(int32_t)) {
          n = next - offset;
          if (!n) throw SegmentCorruptError("truncated stored chunk header");
          break;
        }
        int32_t decoded;
        memcpy(&decoded, bytes.data() + (next - offset), sizeof(decoded));
        auto after = chunkByteBoundary(chunk + 1);
        if (decoded <= 0 || decoded > stored->maxChunkBytes ||
            after <= next || after > limit || after - next <= (int64_t)sizeof(decoded))
          throw SegmentCorruptError("invalid compressed stored chunk");
        auto endDoc = chunkDocBoundary(++chunk);
        if (endDoc <= firstDoc) throw SegmentCorruptError("invalid stored chunk document range");
        visitChunk(firstDoc, next - begin);
        largest = std::max(largest, (int64_t)decoded);
        dirty += (uint32_t)(endDoc - firstDoc) < stored->maxDocsPerChunk && (uint32_t)decoded < stored->chunkTarget;
        firstDoc = endDoc;
        next = after;
      }
      consume(bytes.data(), (size_t)n);
      offset += n;
    }
    if (chunk != end || next != limit) throw SegmentCorruptError("stored chunk range has missing frames");
    return {largest, dirty};
  }

  const char* chunkRegionPtr() const { return chunks; }
  int64_t chunkRegionBytes() const { return stored->chunksBytes; }

  // Copy out the chunk directory: per-chunk first docID and file offset
  // relative to the region start (the final chunk offset is not included).
  void readChunkDirectory(std::vector<int64_t>& firstDocs,
                          std::vector<int64_t>& fileOffsets) const {
    directory.read(firstDocs, fileOffsets);
  }

  void visitChunkDirectory(auto&& visit) const {
    for (int32_t i = 0; i < numChunks(); ++i)
      visit(chunkDocBoundary(i), chunkByteBoundary(i));
  }

private:
  StoredChunkRoute chunkForDoc(int32_t doc) {
    if (doc >= cachedRoute.firstDoc && doc < cachedRoute.endDoc) return cachedRoute;
    auto route = directory.route(doc, cachedRoute);
    decompressChunk(route);
    return route;
  }

  void decompressChunk(StoredChunkRoute route) {
    if (route.number == cachedRoute.number) return;
    auto [start, end] = directory.extent(route.number);
    cachedRoute = {};
    std::optional<OperationReadScope> input;
    auto frame = chunks ? chunks + start : nullptr;
    if (!frame) {
      auto range = core.part(stored->chunks(), PartKind::STORED).subrange(start, end - start);
      auto& scope = input.emplace().scope;
      // On a cold mapping, bring in the chunk without page-fault readahead around it.
      if (ReadAdvice::isDirect(range.file()) && scope.takeAdvice(range.extent().length())) ReadAdvice::direct(range);
      frame = scope.pin(range).data();
    }
    decoded = DecodedStoredChunk::decode({frame, (size_t)(end - start)}, route, *stored,
                                        dictionaryDecoder, decompressor, scratch);
    Signal::emit("storedChunkDecoded", &core, (void*)metadata, &route.number);
    cachedRoute = route;
  }
};

}  // namespace luxir
