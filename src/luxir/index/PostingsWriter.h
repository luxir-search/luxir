// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <assert.h>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <oneapi/tbb/task_group.h>
#include "luxir/index/TrieBuilder.h"
#include "luxir/index/IdRange.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/Signal.h"
#include "luxir/util/StrRef.h"
#include "luxir/store/OutputStream.h"
#include "luxir/store/Directory.h"
#include "luxir/codec/StreamVByte.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/PostingsGroupTable.h"
#include "IndexFieldInfo.h"
#include "luxir/reader/SegmentCatalog.h"
#include "luxir/reader/CatalogRange.h"
#include "luxir/reader/IdFilter.h"
#include "luxir/reader/Space.h"
#include "ScreamingBuilder.h"
#include "luxir/codec/Codec.h"
#include "luxir/codec/PackedTail.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/screaming.h"
#include "LiveDocsWriter.h"
#include "VersionRunBuilder.h"


namespace luxir {

static_assert(kReadViewSlack == SVB_OVERREAD_PAD);

struct WrittenPoints {
  field_parts::Points points;
  field_parts::Bounds bounds;
};

class Metrics;

// Writes a segment's postings, columns, row spaces and catalog.
// An inverter owns its writer. Merge tasks use independent stream checkouts.
class PostingsWriter {
public:
  static constexpr size_t RAM_SPILL_BYTES = 4ULL << 20;

  using IndexFieldInfo = luxir::IndexFieldInfo;

  // The id field's bounds, captured when its dictionary is finalized. Absent
  // when no finalized dictionary was written for it; callers then derive them.
  std::optional<IdRange> idRange;
  std::optional<uint64_t> idDictionaryBlocks;
  // The root id dictionary's membership filter. Set before writing.
  IdFilter::Options idFilterOptions;
  Metrics* metrics = nullptr;  // Node counters, installed by the owning IndexWriter.

private:
  Directory& directory;
  const bool streamingOutput;
  std::vector<RowSpace> spaces;
  CatalogRange catalog;
  int64_t sizeInBytes = 0; // total size of all files written
  // Immutable request births, referenced from segment metadata rather than a field.
  VersionRunsDescriptor versions;
  bool finished = false;

  std::string segStr;

  std::function<bool(int64_t, bool)> accountOutput;
  size_t writeBufferLimit = SIZE_MAX;

  struct DataFile {
    std::unique_ptr<File> file;
    OutputStream out;
    uint32_t fileNum;
    bool available = false;

    DataFile(Directory& dir, std::string_view segStr, uint32_t fileNum, size_t bufferLimit)
        : fileNum(fileNum) {
      auto name = Postings::getIndexFileName(segStr, fileNum);
      file = dir.createFile(name);
      if (!file) throw FileIOException("Failed to create segment file: " + name);
      file->limitWriteBuffer(bufferLimit);
      out.setFile(file.get());
      // Every file starts with its header, so no part starts at offset 0 and
      // the location {0, 0} stays free to mean "no part".
      out.writeBytes(Postings::LUXIR_HEADER);
    }
  };

  std::mutex primaryMutex;
  std::optional<DataFile> primary;
  std::mutex spillMutex;
  std::vector<std::unique_ptr<DataFile>> spillFiles;  // Null slots are reserved for creation.
  std::deque<IndexFieldInfo> fieldInfos;
  std::mutex mutex;  // Field registry and its pool.
public:
  MemPool pool;  // during concurrent writing, access only under mutex (see copyTerm)
  uint64_t segId;
  uint64_t creatorEpoch;

public:
  PostingsWriter(Directory& dir, uint64_t segId, uint64_t creatorEpoch, int32_t maxDoc = -1)
      : directory(dir), streamingOutput(dir.capabilities() & Directory::STREAMING_OUTPUT),
        spaces{{"", maxDoc, {}}}, segStr(Postings::segmentKey(segId, creatorEpoch)),
        segId(segId), creatorEpoch(creatorEpoch) {}

  ~PostingsWriter() {
    if (!streamingOutput || finished) return;
    // Signal every sibling before any file destructor can wait for a transfer.
    if (primary) primary->file->cancelWrite();
    for (auto& file : spillFiles) if (file) file->file->cancelWrite();
  }

  // The inverter's owner samples this at batch boundaries.
  size_t retainedOutputBytes() const noexcept {
    if (!streamingOutput) return 0;
    size_t bytes = primary ? primary->file->pendingWriteBytes() : 0;
    for (const auto& file : spillFiles) if (file) bytes += file->file->pendingWriteBytes();
    return bytes;
  }

  // Only the producer or the owner of an idle inverter inspects the files.
  File::PendingWrite pendingOutput() const noexcept {
    if (!streamingOutput) return {};
    File::PendingWrite result;
    auto include = [&](const DataFile& file) {
      auto writing = file.file->pendingWrite();
      if (writing.began && (!result.began || *writing.began < *result.began)) result.began = writing.began;
      if (!result.error) result.error = std::move(writing.error);
    };
    if (primary) include(*primary);
    for (const auto& file : spillFiles) if (file) include(*file);
    return result;
  }

  void checkOutput() const {
    if (auto error = pendingOutput().error) std::rethrow_exception(error);
  }

  // The owner installs its accounting before writing any checkouts. Merge
  // checkouts may call it concurrently.
  // Staging growth may choose file backing. Codec work is already covered by
  // a merge field lease; an inverter accounts both uses in its active heap.
  void setOutputAccounting(std::function<bool(int64_t delta, bool staging)> account,
                           size_t bufferLimit = SIZE_MAX) {
    accountOutput = std::move(account);
    writeBufferLimit = bufferLimit;
  }

  // For a serial writer with no outstanding checkouts. The caller owns the
  // allowance until all checkouts and encoder state have been released.
  auto withOutputAccounting(std::function<bool(int64_t delta, bool staging)> account) {
    accountOutput.swap(account);
    return scope_guard([this, previous = std::move(account)]() mutable { accountOutput.swap(previous); });
  }

  bool stageBytes(int64_t delta) { return !accountOutput || accountOutput(delta, true); }

  Directory& getDirectory() {
    return directory;
  }

  // Thread-safe; fields may be registered concurrently and in any order
  // (finish() sorts each space's field table by name).
  IndexFieldInfo& addField(SpaceOrdinal space, PackedTerm fieldName) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (!findSpace(space)) throw std::invalid_argument("field references an undeclared row space");
    fieldInfos.emplace_back();
    fieldInfos.back().space = space;
    fieldInfos.back().header.name = fieldName;
    return fieldInfos.back();
  }

  // copies the fieldName into the pool associated with this PostingsWriter.
  IndexFieldInfo& addField(SpaceOrdinal space, std::string_view fieldName) {
    return addField(space, copyTerm(fieldName));
  }

  void addStoredField(SpaceOrdinal space, std::string_view name, int32_t maxDoc,
                      const field_parts::Stored& stored) {
    auto& field = addField(space, name);
    field.header.type = FieldType::BIN;
    field.header.flags = FieldType::STORED;
    field.setPresence({maxDoc, {}});
    field.setStored(stored);
  }

  // Thread-safe copy of a term into this writer's pool; the copy lives until the
  // writer is destroyed.
  PackedTerm copyTerm(std::string_view s) {
    const std::lock_guard<std::mutex> lock(mutex);
    return PackedTerm(pool, s);
  }

  std::span<const field_parts::TermRun> copyTermRuns(std::span<const field_parts::TermRun> runs) {
    using field_parts::TermRun;
    const std::lock_guard<std::mutex> lock(mutex);
    auto* copy = (TermRun*)pool.alloc(runs.size_bytes(), alignof(TermRun));
    std::uninitialized_copy(runs.begin(), runs.end(), copy);
    return {copy, runs.size()};
  }

  // Keep the endpoints in this writer's pool until the catalog is encoded.
  field_parts::DictionaryBounds dictionaryBounds(std::string_view first, std::string_view last,
                                                  FieldType::Type type) {
    using field_parts::DictionaryBounds;
    using Lower = DictionaryBounds::Lower;
    using Upper = DictionaryBounds::Upper;
    const auto cap = FieldType::dictionaryBoundsCap(type);
    const std::lock_guard<std::mutex> lock(mutex);
    PackedTerm lower(pool, first.substr(0, cap));
    auto lowerMode = first.size() > cap ? Lower::ROUNDED : Lower::EXACT;
    if (last.size() <= cap) return {lower, PackedTerm(pool, last), lowerMode, Upper::INCLUSIVE};

    auto prefix = last.substr(0, cap);
    while (!prefix.empty() && (unsigned char)prefix.back() == UCHAR_MAX) prefix.remove_suffix(1);
    if (prefix.empty()) return {lower, PackedTerm(nullptr), lowerMode, Upper::UNBOUNDED};
    PackedTerm::TermBuffer successor;
    std::memcpy(successor.data(), prefix.data(), prefix.size());
    successor[prefix.size() - 1] = (char)((unsigned char)prefix.back() + 1);
    PackedTerm upper(pool, {successor.data(), prefix.size()});
    return {lower, upper, lowerMode, Upper::EXCLUSIVE};
  }


private:
  DataFile& primaryFile() {
    if (!primary) primary.emplace(directory, segStr, Postings::PRIMARY_FILE, writeBufferLimit);
    return *primary;
  }

  static uint64_t alignedTail(const OutputStream& out) {
    return alignUp(out.size(), MAX_ALIGN);
  }

  static bool fits(uint64_t base, uint64_t bytes) {
    return base <= seg_location::maxOffset() && bytes <= seg_location::maxOffset() - base;
  }

  static void checkSliceSize(uint64_t base, uint64_t bytes) {
    if (!fits(base, bytes)) throw std::length_error("segment offset exceeds seg_location");
  }

  static seg_location beginSlice(DataFile& file, size_t bytes) {
    assert(file.out.size() >= Postings::LUXIR_HEADER.size());
    checkSliceSize(alignedTail(file.out), bytes);
    file.out.align(MAX_ALIGN);
    return {file.fileNum, file.out.size()};
  }

  // Hands out the shortest spill file no stream is writing; a new file is created only
  // when every existing one is checked out, so a segment has at most as many spill
  // files as streams that spilled at the same time.
  DataFile& claimSpillFile(size_t bytes) {
    uint32_t number;
    {
      const std::lock_guard lock(spillMutex);
      DataFile* shortest = nullptr;
      for (const auto& file : spillFiles) {
        if (file && file->available && fits(alignedTail(file->out), bytes)
            && (!shortest || file->out.size() < shortest->out.size())) {
          shortest = file.get();
        }
      }
      if (shortest) {
        shortest->available = false;
        return *shortest;
      }
      if (spillFiles.size() == seg_location::maxFilenum()) {
        throw std::length_error("too many segment files");
      }
      spillFiles.emplace_back();
      number = (uint32_t)spillFiles.size();
    }

    auto file = std::make_unique<DataFile>(directory, segStr, number, writeBufferLimit);
    const std::lock_guard lock(spillMutex);
    return *(spillFiles[number - 1] = std::move(file));
  }

  class StagedStream : private RAMFile {
    friend class PostingsWriter;
    PostingsWriter& writer;
    OutputStream out;
    DataFile* spillFile = nullptr;
    seg_location base;
    size_t chargedBytes = 0;

    bool charge(size_t bytes) {
      auto delta = (int64_t)bytes - (int64_t)chargedBytes;
      if (delta && !writer.stageBytes(delta)) return false;
      chargedBytes = bytes;
      return true;
    }

    bool grow(OutputStream& stream, size_t needed) {
      size_t previous = allocatedBytes();
      size_t remaining = RAM_SPILL_BYTES - previous;
      if (needed > remaining) return false;
      size_t capacity = std::min(nextBufferCapacity(stream, needed), remaining);
      if (!charge(previous + capacity)) return false;
      try {
        RAMFile::flushBuffer(stream, capacity);
      } catch (...) {
        charge(previous);
        throw;
      }
      return true;
    }

    void spill(size_t additionalBytes) {
      Signal::emit("stagedStreamToFile");
      RAMFile::flushBuffer(out, 0);
      checkSliceSize(size(), additionalBytes);
      auto bytes = size() + additionalBytes;
      spillFile = &writer.claimSpillFile(bytes);
      base = beginSlice(*spillFile, bytes);
      if (size() != 0) spillFile->out.appendFile(*this);
      else clear();
      charge(0);
    }

    void flush(OutputStream& stream, bool deferNewBuffer, size_t minCapacity) override {
      if (spillFile) {
        auto& physical = spillFile->out;
        returnBuffer(stream, physical);
        if (minCapacity != 0) physical.reserve((uint32_t)minCapacity);
        else physical.flush(deferNewBuffer);
        if (!deferNewBuffer) borrowBuffer(stream, physical);
        return;
      }

      if (deferNewBuffer) {
        RAMFile::flushBuffer(stream, 0);
        return;
      }
      size_t needed = std::max(minCapacity, size_t{1});
      if (!grow(stream, needed)) {
        spill(needed);
        auto& physical = spillFile->out;
        physical.reserve((uint32_t)needed);
        borrowBuffer(stream, physical);
      }
    }

    void close(OutputStream& stream) override {
      flush(stream, true, 0);
    }

    void appendFile(OutputStream& stream, RAMFile& file) override {
      size_t bytes = file.size();
      if (!spillFile && bytes > stream.reserved()) {
        if (!grow(stream, bytes)) spill(bytes);
      }
      if (spillFile) {
        checkSliceSize(base.offset(), stream.size());
        checkSliceSize(base.offset() + stream.size(), bytes);
        auto& physical = spillFile->out;
        returnBuffer(stream, physical);
        physical.appendFile(file);
        borrowBuffer(stream, physical, bytes);
      } else {
        file.appendTo(stream);
        file.clear();
      }
    }

    field_parts::Slice finish() {
      uint64_t bytes = out.size();
      if (spillFile) {
        checkSliceSize(base.offset(), bytes);
        returnBuffer(out, spillFile->out);
        const std::lock_guard lock(writer.spillMutex);
        spillFile->available = true;
        return {base, bytes};
      }
      RAMFile::flushBuffer(out, 0);
      assert(size() == bytes);
      const std::lock_guard lock(writer.primaryMutex);
      auto& primary = writer.primaryFile();
      auto location = beginSlice(primary, bytes);
      appendTo(primary.out);
      return {location, bytes};
    }

  public:
    explicit StagedStream(PostingsWriter& writer) : RAMFile(""), writer(writer), out(this) {}

    // A spilled file stays unavailable on abandon. The failed segment is
    // discarded without flushing any of its remaining buffered writes.
    ~StagedStream() override {
      clear();
      charge(0);
    }

    OutputStream& output() noexcept { return out; }
  };

public:
  class OutputStreamPtr {
    friend class PostingsWriter;
    std::unique_ptr<StagedStream> stream;

    explicit OutputStreamPtr(PostingsWriter& writer)
        : stream(std::make_unique<StagedStream>(writer)) {}

  public:
    OutputStreamPtr() = default;
    explicit operator bool() const noexcept { return stream != nullptr; }
    OutputStream& operator*() const noexcept { return stream->output(); }
    OutputStream* operator->() const noexcept { return &stream->output(); }
    uint64_t pos() const noexcept { return stream->output().size(); }
  };

  field_parts::Slice finishStream(OutputStreamPtr&& checkout) {
    assert(checkout.stream && &checkout.stream->writer == this);
    auto stream = std::move(checkout.stream);
    return stream->finish();
  }

  // A term or posting stream needs a file extent only if it contains bytes.
  field_parts::Slice finishNonemptyStream(OutputStreamPtr&& checkout) {
    assert(checkout.stream && &checkout.stream->writer == this);
    if (checkout.pos()) return finishStream(std::move(checkout));
    checkout.stream.reset();
    return {};
  }

  void writeVersionRuns(const VersionRunBuilder& builder) {
    if (!spaces.front().maxDoc) return;
    auto stream = getOutputStream();
    VersionRunsOutput output(*stream, (uint32_t)((builder.size() + VersionRuns::BLOCK_SIZE - 1) / VersionRuns::BLOCK_SIZE));
    auto count = builder.finish(output, (uint32_t)spaces.front().maxDoc);
    auto trailerOff = output.finish(count);
    versions = VersionRunsDescriptor{finishStream(std::move(stream)), trailerOff, count};
  }

  class VersionRunsWriter {
    PostingsWriter& writer;
    OutputStreamPtr stream;
    std::optional<VersionRunsOutput> output;
    VersionRunBuilder builder;
    uint32_t lastStart = 0;
    bool added = false;
    uint32_t blockBound;

    VersionRunsOutput& target() {
      if (!output) {
        stream = writer.getOutputStream();
        output.emplace(*stream, blockBound);
      }
      return *output;
    }

  public:
    explicit VersionRunsWriter(PostingsWriter& writer, uint32_t blockBound = 0) : writer(writer),
        builder([this](std::span<const char> block, uint32_t first) { target().add(block, first); }), blockBound(blockBound) {}
    VersionRunsWriter(VersionRunsWriter&&) = delete;

    // split starts a run even when the version equals the previous one.
    void add(uint32_t firstDocId, uint64_t version, bool split = false) {
      if (added ? firstDocId <= lastStart : firstDocId != 0) {
        throw std::runtime_error("Request-version runs must start at zero and increase");
      }
      builder.add(firstDocId, version, split);
      lastStart = firstDocId;
      added = true;
    }

    void finish() {
      if (added) {
        auto count = builder.finish(target(), (uint32_t)writer.spaces.front().maxDoc);
        auto trailerOff = target().finish(count);
        output.reset();
        writer.versions = VersionRunsDescriptor{writer.finishStream(std::move(stream)), trailerOff, count};
      }
    }
  };

  OutputStreamPtr getOutputStream() {
    return OutputStreamPtr(*this);
  }

  template <std::size_t N>
  std::array<OutputStreamPtr, N> getOutputStreams() {
    std::array<OutputStreamPtr, N> streams;
    for (auto& stream : streams) stream = getOutputStream();
    return streams;
  }

  uint64_t getSegId() const {
    return segId;
  }

  // returns true if anything was written.
  // If filenames is non-null, appends the names of files written (for fsync at commit time).
  bool finish(std::vector<std::string>* filenames = nullptr, std::vector<FileDescriptor>* descriptors = nullptr) {

    if (finished) return false; // already called
    auto maxDoc = spaces.front().maxDoc;
    for (size_t index = 1; index < spaces.size(); index++) {
      const auto& space = spaces[index];
      if (!space.ownership.ends || space.maxDoc <= 0) {
        throw std::invalid_argument("unfinished row space: " + std::string(space.path));
      }
      auto parent = spaceParentPath(space.path);
      auto entry = std::find_if(spaces.begin(), spaces.end(),
          [&](const auto& candidate) { return candidate.path == parent; });
      if (entry == spaces.end() || entry->maxDoc <= 0) {
        throw std::invalid_argument("row space has no parent rows: " + std::string(space.path));
      }
    }
    if (fieldInfos.empty() && maxDoc <= 0) return false; // no data added

    if (!validSpaceDocCount(maxDoc)) throw std::invalid_argument("root doc count out of range");
    if (maxDoc > 0 && (!versions.slice || versions.count == 0)) {
      throw std::runtime_error("Segment has no request birth versions");
    }

    for (const auto& file : spillFiles) {
      if (!file || !file->available) throw std::logic_error("unfinished spilled checkout");
    }
    Signal::emit("postingsBeforeCollapse", this);
    primaryFile();
    writeCatalog();

    // The PackedTail decoder used by postings iteration (PackedTail::OVERREAD),
    // the StreamVByte AVX decoder of the term dictionary runs, and the
    // LinearPack bulk decoder used by ord columns, may read up to
    // SVB_OVERREAD_PAD bytes past the encoded data. Reserve that slack at the end of
    // every pure-data file so the read stays in bounds (ord columns write no pad
    // of their own). The catalog supplies this slack in file 0, and its
    // directory length must be the last bytes of that file.
    static const char svbPad[SVB_OVERREAD_PAD] = {};
    for (auto& file : spillFiles) file->out.write(svbPad, SVB_OVERREAD_PAD);

    if (filenames) filenames->reserve(filenames->size() + 1 + spillFiles.size());
    auto finishFile = [&](DataFile& dataFile) {
      sizeInBytes += dataFile.out.size();
      dataFile.out.close();
      directory.finishFile(*dataFile.file);
      if (descriptors) descriptors->push_back(dataFile.file->descriptor());
      if (filenames) filenames->emplace_back(dataFile.file->name());
    };
    finishFile(*primary);
    for (auto& file : spillFiles) finishFile(*file);

    finished = true;
    fieldInfos.clear();
    spillFiles.clear();
    primary.reset();
    return true;
  }

  void setMaxDoc(int max) {
    if (!validSpaceDocCount(max)) throw std::invalid_argument("root doc count out of range");
    spaces.front().maxDoc = max;
  }

  int32_t getMaxDoc(SpaceOrdinal space) const {
    const auto* descriptor = findSpace(space);
    if (!descriptor) throw std::invalid_argument("unknown row space");
    if (space != SpaceOrdinal::ROOT && !descriptor->ownership.ends) throw std::invalid_argument("row space count is not finalized");
    return descriptor->maxDoc;
  }

  int32_t getMaxSpaceRows() const {
    int32_t count = spaces.front().maxDoc;
    for (const auto& space : spaces) count = std::max(count, space.maxDoc);
    return count;
  }

  // Declare a child space before its fields. Ownership streams use the same
  // checkout mechanism as field data.
  SpaceOrdinal addSpace(std::string_view path) {
    auto parent = spaceParentPath(path);
    bool hasParent = false;
    for (const auto& space : spaces) {
      if (space.path == path) throw std::invalid_argument("duplicate row space path");
      if (space.path == parent) hasParent = true;
    }
    if (finished || !validChildSpacePath(path) || !hasParent) {
      throw std::invalid_argument("invalid row space declaration");
    }
    auto* data = (char*)pool.alloc(path.size());
    std::memcpy(data, path.data(), path.size());
    spaces.push_back({std::string_view(data, path.size()), 0, {}});
    return (SpaceOrdinal)(spaces.size() - 1);
  }

  std::string_view spacePath(SpaceOrdinal ordinal) const { return spaces.at((size_t)ordinal).path; }

  // Attach the final row count and encoded ownership after indexing.
  void finishSpace(SpaceOrdinal ordinal, int32_t count, OwnershipDescriptor ownership) {
    if (finished || ordinal == SpaceOrdinal::ROOT || !findSpace(ordinal)
        || count <= 0 || !validSpaceDocCount(count) || !ownership.ends) {
      throw std::invalid_argument("invalid row space finalization");
    }
    auto& space = spaces[(size_t)ordinal];
    if (space.ownership.ends) throw std::invalid_argument("row space already finalized");
    space.maxDoc = count;
    space.ownership = ownership;
  }

  const CatalogRange& catalogRange() const noexcept { return catalog; }

  // Charges working memory held until a field finishes, such as an id filter
  // builder, to the owner's budget along with staged streams.
  void accountRam(int64_t delta) {
    if (accountOutput && delta) accountOutput(delta, false);
  }

  class StagedRam {
    PostingsWriter& writer;
    int64_t charged = 0;

  public:
    explicit StagedRam(PostingsWriter& writer) : writer(writer) {}
    StagedRam(const StagedRam&) = delete;
    ~StagedRam() { writer.accountRam(-charged); }

    int64_t size() const { return charged; }
    void resize(int64_t bytes) {
      writer.accountRam(bytes - charged);
      charged = bytes;
    }
  };

  int64_t getSizeInBytes() {
    return sizeInBytes;
  }

  // Write liveDocs bitmap for documents that were marked as deleted during indexing
  // Returns the liveGen (generation number) used for the file, or 0 if no file was written
  uint64_t writeLiveDocs(const screaming::FixedBitSet& liveBits, int32_t numLiveDocs);

private:
  const RowSpace* findSpace(SpaceOrdinal ordinal) const {
    return (size_t)ordinal < spaces.size() ? &spaces[(size_t)ordinal] : nullptr;
  }

  void writeCatalog() {
    RAMFile tail("");
    OutputStream out(&tail);
    SegmentCatalogWriter writer(out);
    writeFieldTables(writer);
    std::vector<uint32_t> files;
    files.reserve(spillFiles.size() + 1);
    files.push_back(Postings::PRIMARY_FILE);
    for (const auto& file : spillFiles) files.push_back(file->fileNum);
    writer.finish(files, versions);
    out.close();
    primary->out.align(MAX_ALIGN);
    auto start = primary->out.size();
    checkSliceSize(start, tail.size());
    catalog = {start, tail.size(), tail.digest()};
    primary->out.appendFile(tail);
  }

  void writeFieldTables(SegmentCatalogWriter& writer) {
    std::vector<SpaceOrdinal> order;
    order.reserve(spaces.size());
    for (size_t i = 0; i < spaces.size(); i++) order.push_back((SpaceOrdinal)i);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
      return spaces[(size_t)a].path < spaces[(size_t)b].path;
    });
    // PostingsReader::findOrdinal does a binary search over the field offsets array, so
    // fields must be written in sorted name order.  Callers that flush fields
    // in sorted order already satisfy this, but some resources (like
    // stored-fields) are appended at the very end of flush; sort defensively
    // here to support arbitrary addField ordering.
    std::vector<IndexFieldInfo*> sortedInfos;
    sortedInfos.reserve(fieldInfos.size());
    // A field is present in the catalog only if it has rows in this space.
    for (auto& field : fieldInfos) {
      if (field.header.docsWithField != 0) {
        sortedInfos.push_back(&field);
      } else if (field.header.parts.size() != 0) {
        throw std::logic_error("field has parts but no docs");
      }
    }
    std::sort(sortedInfos.begin(), sortedInfos.end(), [&](const auto* a, const auto* b) {
      return a->space != b->space
          ? spaces[(size_t)a->space].path < spaces[(size_t)b->space].path
          : a->header.name < b->header.name;
    });
    for (size_t i = 1; i < sortedInfos.size(); i++) {
      if (sortedInfos[i - 1]->space == sortedInfos[i]->space
          && sortedInfos[i - 1]->header.name == sortedInfos[i]->header.name) {
        throw std::invalid_argument("duplicate field in row space");
      }
    }
    size_t first = 0;
    for (auto ordinal : order) {
      writer.beginSpace(spaces[(size_t)ordinal]);
      while (first < sortedInfos.size() && sortedInfos[first]->space == ordinal) {
        const auto& field = *sortedInfos[first++];
        writer.addField(field);
      }
    }
  }

};


using OutputStreamPtr = PostingsWriter::OutputStreamPtr;  // for convenience


class TextNormsView {
  std::span<const uint8_t> ordinalNorms;
  const screaming::BitSet* docsBitset = nullptr;
  mutable std::optional<screaming::BitSet::Iterator> docsIter;
  mutable int32_t lastDoc = -1;

public:
  TextNormsView() = default;

  TextNormsView(std::span<const uint8_t> ordinalNorms, const screaming::BitSet* docsBitset)
      : ordinalNorms(ordinalNorms), docsBitset(docsBitset) {
  }

  bool empty() const {
    return ordinalNorms.empty();
  }

  uint32_t normForDoc(int32_t docid) const {
    if (ordinalNorms.empty()) {
      return 0;
    }
    if (docsBitset == nullptr) {
      assert(docid >= 0 && (size_t)docid < ordinalNorms.size());
      return (uint32_t) ordinalNorms[(size_t)docid];
    }

    if (!docsIter.has_value() || docid <= lastDoc) {
      docsIter.emplace(*docsBitset);
    }
    [[maybe_unused]] int32_t found = docsIter->advance(docid);
    assert(found == docid);
    lastDoc = docid;
    int32_t ord = docsIter->rank();
    assert(ord >= 0 && (size_t)ord < ordinalNorms.size());
    return (uint32_t) ordinalNorms[(size_t)ord];
  }
};


// A (norm -> maxTf) surface that tracks which norms are set, so raising,
// walking, and clearing it cost the norms present rather than all 256: most
// terms touch a handful of norms.
struct NormSurface {
  static constexpr uint32_t NUM_NORMS = 256;
  std::array<uint32_t, NUM_NORMS> maxTf{};
  std::array<uint64_t, NUM_NORMS / 64> present{};

  void raise(uint32_t norm, uint32_t tf) {
    assert(norm <= 255);
    present[norm >> 6] |= 1ull << (norm & 63);
    maxTf[norm] = std::max(maxTf[norm], tf);
  }

  // Calls fn(norm, tf) for every point of the Pareto frontier: norms ascending
  // where maxTf strictly rises.
  template <class Fn>
  void forEachFrontierPoint(Fn&& fn) const {
    uint32_t runningMaxTf = 0;
    for (uint32_t word = 0; word < present.size(); word++) {
      for (uint64_t bits = present[word]; bits != 0; bits &= bits - 1) {
        uint32_t norm = word * 64 + (uint32_t) std::countr_zero(bits);
        uint32_t tf = maxTf[norm];
        if (tf > runningMaxTf) {
          fn(norm, tf);
          runningMaxTf = tf;
        }
      }
    }
  }

  void clear() {
    for (uint32_t word = 0; word < present.size(); word++) {
      for (uint64_t bits = present[word]; bits != 0; bits &= bits - 1) {
        maxTf[word * 64 + (uint32_t) std::countr_zero(bits)] = 0;
      }
      present[word] = 0;
    }
  }
};

// Block size bound and the run split test setting for the term dictionary writer.
class TextWriterSettings {
  // A block of 32 terms uses at most 8,286 bytes for the packed first term,
  // two vlong bases, prefix length, pulse mask code and mask, suffix length vint, hashes,
  // prefix/suffix lengths and 31 full suffixes. Eight run lengths take 40
  // bytes. Docs ends, TTF and positions take 970 bytes (three vlongs per
  // term plus the positions end). Packed-block counts and doc frequencies
  // and group frontier sizes take 408 bytes (three SVB runs). Pulsed docs and positions take another
  // 272 (64 SVB values).
  // Each impact frontier has a two-byte count and up to 256 points of one
  // norm byte and a five-byte TF delta, or 49,216 bytes for the block.
  // The sum is at most 59,192 bytes, even charging all lanes at once.
  static constexpr uint32_t TERMS = Postings::TERMS_BLOCK_SIZE;
  static constexpr uint32_t HEADER_BYTES = PackedTerm::MAX_BYTES + 2 * MAX_VLONG_SIZE
      + 1 + 1 + sizeof(uint32_t) + MAX_VINT_SIZE;
  static constexpr uint32_t TERM_BYTES = TERMS + (TERMS - 1) * (2 + PackedTerm::MAX_LEN);
  static constexpr uint32_t MAX_BLOCK_BYTES = HEADER_BYTES + TERM_BYTES + 8 * MAX_VINT_SIZE
      + (3 * TERMS + 1) * MAX_VLONG_SIZE + 3 * (svbKeyBytes(TERMS) + TERMS * sizeof(uint32_t))
      + svbKeyBytes(2 * TERMS) + 2 * TERMS * sizeof(uint32_t)
      + TERMS * (2 + NormSurface::NUM_NORMS * (1 + MAX_VINT_SIZE));
  static_assert(NormSurface::NUM_NORMS >= 128 && NormSurface::NUM_NORMS < (1u << 14));
  static_assert(TERMS == std::numeric_limits<uint32_t>::digits);
  static_assert(MAX_BLOCK_BYTES == 59192 && MAX_BLOCK_BYTES <= Postings::TERM_GUIDE_SPAN_BYTES);

protected:
  // A serial writer starts a new run once the current one passes this many
  // dictionary bytes. Offsets do not depend on runs, so only tests split.
  inline static std::atomic<uint64_t> splitBytes = UINT64_MAX;  // Sampled at construction.

public:
  static uint64_t setRunSplitBytesForTests(uint64_t bytes) {
    return splitBytes.exchange(bytes);
  }
};

// Writes a field or partition of the term dictionary and postings.
// TODO: Specialize the writer for fields without positions.
class TextWriter : public TextWriterSettings {
public:
  // Shared by a serial field writer and the coordinator stitching range dictionaries.
  class DictionaryRouting : private TrieBuilder {
    static constexpr size_t GUIDE_RAM_BYTES = 64 << 10;
    static constexpr size_t GUIDE_BUFFER_BYTES = 4 << 10;
    PostingsWriter::StagedRam trieRam, guideRam;
    std::optional<ScratchBytes> guide;
    std::string groupKey, pendingKey;
    std::vector<char> entry;
    uint64_t pendingStart = 0;
    uint32_t groupBytes = 0, groupBlocks = 0;

    void writeGroup() {
      entry.clear();
      entry.push_back((char)groupKey.size());
      entry.insert(entry.end(), groupKey.begin(), groupKey.end());
      appendShortLE(entry, (uint16_t)groupBytes);
      appendVint(entry, groupBlocks);
      guide->append({entry.data(), entry.size()}, [&](size_t peak) {
        guideRam.resize((int64_t)peak);
        return true;
      });
      guideRam.resize((int64_t)guide->ramBytes());
      groupBytes = groupBlocks = 0;
    }

    void closeBlock(uint64_t end) {
      auto bytes = end - pendingStart;
      assert(end > pendingStart && bytes <= Postings::TERM_GUIDE_SPAN_BYTES);
      if (bytes > Postings::TERM_GUIDE_SPAN_BYTES - groupBytes) {
        writeGroup();
        groupKey = pendingKey;
      }
      groupBytes += (uint32_t)bytes;
      ++groupBlocks;
    }

  public:
    explicit DictionaryRouting(PostingsWriter& writer)
        : trieRam(writer), guideRam(writer), guide(std::in_place, writer.getDirectory().privateTemps,
            writer.getDirectory().privateTemps.empty() ? SIZE_MAX : GUIDE_RAM_BYTES, GUIDE_BUFFER_BYTES) {}
    using TrieBuilder::blockCount;
    using TrieBuilder::useScratch;

    static size_t guideWorkspace(size_t blocks, bool filesystem, size_t maxLength) {
      size_t worst = blocks * (1 + maxLength + sizeof(uint16_t) + MAX_VINT_SIZE);
      return 3 * (filesystem ? std::min(worst, GUIDE_RAM_BYTES) + GUIDE_BUFFER_BYTES : worst);
    }

    // Block zero is implicit in the trie and starts the first guide group.
    void add(std::string_view key, uint32_t ord, uint64_t start) {
      if (!ord) {
        assert(key.empty() && start == 0);
        return;
      }
      TrieBuilder::add(key, ord);
      trieRam.resize((int64_t)bytes().capacity());
      closeBlock(start);
      pendingStart = start;
      pendingKey = key;
    }

    std::pair<uint64_t, size_t> writeTrie(OutputStream& out) {
      auto root = finish();
      trieRam.resize((int64_t)bytes().capacity());
      auto size = writeTo(out);
      releaseBuffer();
      trieRam.resize(0);
      return {root, size};
    }

    uint64_t finishGuide(OutputStream& out, uint64_t dictionaryBytes, uint64_t routingBytes) {
      uint64_t size = 0;
      if (routingBytes > Postings::TERM_GUIDE_SPAN_BYTES) {
        closeBlock(dictionaryBytes);
        writeGroup();
        guide->finish();
        guideRam.resize((int64_t)guide->ramBytes());
        size = guide->size();
        if (size > UINT32_MAX) throw std::length_error("term directory is too large");
        std::array<char, GUIDE_BUFFER_BYTES> buffer;
        for (uint64_t offset = 0; offset < size;) {
          auto window = std::span(buffer).first(std::min<uint64_t>(buffer.size(), size - offset));
          guide->read(offset, window);
          out.write(window.data(), window.size());
          offset += window.size();
        }
      }
      guide.reset();
      guideRam.resize(0);
      return size;
    }
  };

  static constexpr int32_t L1_PERIOD = PostingsGroupTable::BLOCKS_PER_GROUP;
  static constexpr int32_t kCheckpointStride = 8;
  static inline int32_t checkpointStrideForTests = kCheckpointStride;

  static size_t routingWorkspace(uint64_t terms, bool filesystem, size_t longestTerm) {
    auto blocks = Postings::termBlockCount(terms);
    return 3 * blocks * sizeof(uint64_t) + TrieBuilder::encodedWorkspace(blocks, filesystem, longestTerm)
        + DictionaryRouting::guideWorkspace(blocks, filesystem, longestTerm);
  }

  // A run's first term, block and postings offsets within the partition.
  struct RunStart {
    int32_t termOrd;  // First term ordinal in the partition.
    int32_t blockOrd;  // First block ordinal in the partition.
    uint64_t docsStart;  // Byte offset relative to the partition's docs stream.
    uint64_t positionsStart;  // Byte offset relative to the partition's positions stream.
  };

  // A finished serial field or partition before stitching its dictionary.
  struct RangeResult {
    std::vector<uint64_t> termBlockOffsets;  // Relative to the partition's dictionary.
    std::vector<RunStart> runs;  // Cuts at term block boundaries.
    std::vector<std::string> separatorKeys;
    int64_t separatorBytes = 0;  // Sum of the individual key capacities.
    std::string firstTerm;
    std::string lastTerm;
    int64_t sumDocFreq = 0;
    int64_t sumTotalTermFreq = 0;
    uint64_t dictionaryBytes = 0;
    uint64_t docsBytes = 0;
    uint64_t posBytes = 0;
    int64_t nTerms = 0;
    int32_t nBlocks = 0;
    uint8_t segFlags = 0;  // Data facts collected while writing this partition.
    std::unique_ptr<PostingsWriter::StagedRam> frequentRam;
    std::vector<field_parts::FrequentTerm> frequentTerms;

    int64_t indexBytes() const {
      return (int64_t)(termBlockOffsets.capacity() * sizeof(uint64_t)
          + runs.capacity() * sizeof(RunStart) + separatorKeys.capacity() * sizeof(std::string))
          + separatorBytes;
    }

    void appendRuns(std::vector<field_parts::TermRun>& destination, int32_t termOrd, int32_t blockOrd,
                    field_parts::Slice docs, field_parts::Slice positions) const {
      assert(docs.bytes == docsBytes && positions.bytes == posBytes);
      auto slice = [](field_parts::Slice stream, uint64_t start, uint64_t end) {
        return end == start ? field_parts::Slice{} : stream.subSlice(start, end - start);
      };
      for (size_t i = 0; i < runs.size(); ++i) {
        const auto& run = runs[i];
        const auto* next = i + 1 == runs.size() ? nullptr : &runs[i + 1];
        destination.push_back({termOrd + run.termOrd, blockOrd + run.blockOrd,
            slice(docs, run.docsStart, next ? next->docsStart : docsBytes),
            slice(positions, run.positionsStart, next ? next->positionsStart : posBytes)});
      }
    }
  };

  // Dense summaries use one byte per df and implicit ordinals. Otherwise
  // write positive deltas between one-based ordinals followed by the dfs.
  static void checkFrequentOrdinalCount(int64_t terms) {
    if ((uint64_t)terms > UINT32_MAX) {
      throw std::length_error("frequent-term summary requires at most 4294967295 dictionary terms per field");
    }
  }

  class FrequentTermsOutput {
    PostingsWriter& writer;
    PostingsWriter::OutputStreamPtr stream;
    bool dense;
    uint32_t previous = 0;

  public:
    FrequentTermsOutput(PostingsWriter& writer, int32_t docs)
        : writer(writer), stream(writer.getOutputStream()),
          dense(field_parts::frequentTermLocalCutoff(docs) == 1) {}

    void append(std::span<const field_parts::FrequentTerm> terms, int64_t base) {
      size_t checked = 0;
      for (const auto& term : terms) {
        if (!(checked++ & 4095) && oneapi::tbb::is_current_task_group_canceling()) {
          throw std::runtime_error("frequent term write cancelled");
        }
        if (dense) {
          stream->write((char)term.df);
        } else {
          auto next = (uint32_t)(base + term.ordinal + 1);
          stream->writeVint(next - previous);
          stream->writeVint(term.df);
          previous = next;
        }
      }
    }

    field_parts::Slice finish() { return writer.finishStream(std::move(stream)); }
  };

  // Bytes one term run put in the docs stream, by section, plus term counts
  // by postings shape.  Every writer keeps this tally; finishTermRun() adds
  // it to the per-field totals while collectDocsFileBytes is set, which is
  // how size tests and measurements break the docs file down.
  struct DocsFileBytes {
    uint64_t groupTable = 0;  // Packed frontiers and fixed-width entries.
    uint64_t groupCheckpoints = 0;  // Inline checkpoint counts and entries.
    uint64_t l0Headers = 0;  // L0 block headers, with their vint lengths
    uint64_t fullDocs = 0;   // full blocks: token byte plus doc body
    uint64_t fullFreqs = 0;  // full blocks: tf block
    uint64_t tailDocs = 0;   // partial last block: docs
    uint64_t tailFreqs = 0;  // partial last block: tfs
    uint64_t pulsedTerms = 0;    // terms stored in the dictionary only
    uint64_t tailOnlyTerms = 0;  // docs-stream terms without a full block
    uint64_t blockTerms = 0;     // terms with at least one full block

    uint64_t total() const {
      return groupTable + groupCheckpoints + l0Headers + fullDocs + fullFreqs + tailDocs + tailFreqs;
    }

    DocsFileBytes& operator+=(const DocsFileBytes& other) {
      groupTable += other.groupTable;
      groupCheckpoints += other.groupCheckpoints;
      l0Headers += other.l0Headers;
      fullDocs += other.fullDocs;
      fullFreqs += other.fullFreqs;
      tailDocs += other.tailDocs;
      tailFreqs += other.tailFreqs;
      pulsedTerms += other.pulsedTerms;
      tailOnlyTerms += other.tailOnlyTerms;
      blockTerms += other.blockTerms;
      return *this;
    }
  };

  static inline std::atomic<bool> collectDocsFileBytes{false};

  // Per-field totals collected while collectDocsFileBytes is set, keyed by
  // field name (ranged merge writers have none and report under "").
  static std::unordered_map<std::string, DocsFileBytes> docsFileBytesByField() {
    std::lock_guard lock(docsFileBytesMutex());
    return docsFileBytesTotals();
  }

  static void clearDocsFileBytes() {
    std::lock_guard lock(docsFileBytesMutex());
    docsFileBytesTotals().clear();
  }

  static std::string separatorKey(std::string_view previous, std::string_view first) {
    uint32_t minLen = (uint32_t) std::min(previous.size(), first.size());
    uint32_t mismatch = 0;
    while (mismatch < minLen
           && (uint8_t) previous[mismatch] == (uint8_t) first[mismatch]) {
      mismatch++;
    }
    assert(mismatch < first.size());
    if (mismatch < previous.size()) {
      assert((uint8_t) previous[mismatch] < (uint8_t) first[mismatch]);
    }
    return std::string(first.substr(0, mismatch + 1));
  }

private:
  PostingsWriter& postingsWriter;
  SpaceOrdinal space;
  PackedTerm name = PackedTerm(nullptr);
  FieldType::Type type = FieldType::NONE;
  FieldType::flag_type flags = 0;  // Schema flags for the field being written.

  std::array<OutputStreamPtr, 3> streams; // holders for the streams we are using.
  OutputStream& termOutput;    // output stream for termFile
  OutputStream& docOutput;     // output stream for docFile
  OutputStream& posOutput;     // output stream for posFile


  //
  // variable naming:
  // *loc* refers to absolute locations in a file, usually obtained via OutputStream::size()
  // *off* / *offset* refers to offsets relative to something else (i.e. a location)
  //

  // needed to build each block
  std::vector<TermRef> termList;  // list of terms in the current term block, pointing into termBytes
  // Block-local term storage: startTerm() copies each term here because flushTerms()
  // re-reads the block's terms for prefix encoding, so callers need not keep term
  // bytes alive past the startTerm() call.  Slot i backs termList[i].
  std::array<char, Postings::TERMS_BLOCK_SIZE * PackedTerm::MAX_BYTES> termBytes;
  std::vector<uint64_t> termDocsSizes;  // docs stream bytes per term, 0 when pulsed
  std::vector<uint32_t> termPackedBlocks;
  std::vector<uint32_t> termGroupFrontierBytes;  // Group frontier bytes, for one metadata suffix range.
  std::vector<uint32_t> termDocFreqs;
  std::vector<uint64_t> termTtfCodes;
  std::vector<uint64_t> termPosOffsets;  // Block-relative positions starts, plus the end at flush.
  std::vector<uint32_t> pulsed; // pulsed doc/pos values for terms with a single occurrence
  uint32_t termPulsedMask = 0;

  // needed for each term
  std::vector<int32_t> docs; // list of documents containing a term
  std::vector<int32_t> tfreqs; // term freqs - number of times the term appears in each document (parallel vector to "docs")
  std::array<int32_t, Postings::POSITIONS_BLOCK_SIZE> posdeltas;
  size_t positionCount = 0;

  // base (starting) values int the associated output streams to calculate offsets from
  int64_t termsLoc=0;
  int64_t docsLoc;
  int64_t posLoc;

  int64_t locOfPositionsForTermBlock;
  int64_t locOfDocsForTermBlock;
  int64_t locOfPositionsForTerm;
  int64_t locOfDocsForTerm;

  // Absolute posOutput location of the position block that holds the current
  // doc block's first position.  Captured when a doc block starts (startDoc
  // with an empty docs buffer): at that moment posOutput holds exactly the
  // fully flushed position blocks, so its size is the in-progress block's
  // start - the block the next position lands in.  Consumed by appendL0Block.
  int64_t pendingBlockPosByteOff = 0;

  int32_t docsFlushed;  /// number of documents flushed for the current term so far
  uint32_t termPackedBlockCount = 0;
  int64_t copiedPositionBlocks = 0;
  int32_t curTf = 0;    /// occurrences (term freq) seen so far for the current doc
  int64_t ttfAcc = 0;   /// total term freq (sum of tf over docs) accumulated for the current term
  uint32_t prevDocBlockLast = 0;  /// last doc id of the previous flushed doc block (cross-block delta base); reset per term
  uint32_t l1GroupLastDoc = 0;    /// last doc id in the buffered L1 group
  int32_t l1GroupBlockCount = 0;
  uint64_t l1GroupTfSum = 0;
  uint32_t l1GroupMaxTf = 0;
  std::array<uint32_t, L1_PERIOD> l1BlockLastDocs{};
  std::array<uint64_t, L1_PERIOD> l1BlockBodyOffsets{};
  // Group-level (norm -> maxTf) surface for the buffered L1 group, merged from
  // each flushed block's frontier points. The group table stores its Pareto
  // frontier (same staircase as L0 and the term dictionary) so group bounds
  // come from real (norm, tf) pairs, not a cross-doc (maxTf, minNorm) corner.
  NormSurface l1GroupSurface;
  std::vector<char> groupEntries;  // Packed term-relative entries, reused across terms.
  std::vector<char> groupFrontiers;  // Packed group frontiers, in group order.
  uint64_t groupCumTf = 0;  // Sum of tf in completed groups of this term.
  PostingsWriter::StagedRam groupRam{postingsWriter};


  // Index level for this field, decoded from the field flags in startField().  These gate
  // whether the freq stream and position stream are written at all.
  bool hasFreqs = false;
  bool hasPositions = false;
  bool hasNorms = false;
  TextNormsView norms;

  RangeResult result;
  PostingsWriter::StagedRam blockIndexRam{postingsWriter};
  const uint64_t runSplitBytes = splitBytes.load(std::memory_order_relaxed);
  DictionaryRouting routing{postingsWriter};
  bool buildTrie = true;
  std::array<char, PackedTerm::MAX_BYTES> lastTermOfPrevBlock{};
  uint32_t lastTermOfPrevBlockLen = 0;
  bool hasLastTermOfPrevBlock = false;
  int64_t sumTotalTermFreq = 0; // updated in endTerm
  int64_t sumDocFreq = 0; // updated in endTerm
  int64_t numTerms;  // Number of terms in completed dictionary blocks.
  int32_t summaryDocs = 0;
  int32_t summaryCutoff = INT32_MAX;
  uint8_t segFlags = 0;  // Data facts from the kept terms.
  // A root ID dictionary's membership filter, fed with the hash each term block keeps.
  std::optional<IdFilter::Builder> idFilter;
  int64_t idFilterRam = 0;  // Charged for idFilter.

  // TODO: pool allocate this
  std::vector<char> compressed_output;
  std::vector<char> header_output;
  std::vector<char> group_output;
  NormSurface blockSurface;
  std::vector<uint32_t> frontierNorms;
  std::vector<uint32_t> frontierTfs;
  // Term-level (maxTf, norm) surface accumulated across the whole term, so the
  // term dictionary can store the term's impact frontier: a scorer's global
  // max score must come from stored data, never a walk of the postings.
  NormSurface termSurface;
  std::vector<char> termImpactRun;  // Encoded frontiers for the current term block.
  static inline bool disableL0CheckpointWrite =
      std::getenv("LUXIR_DISABLE_L0_CHECKPOINT_WRITE") != nullptr;
  DocsFileBytes docsFileBytes;  // this term run's tally, see DocsFileBytes

private:  // some internal utility methods... not for use by indexers
  static std::mutex& docsFileBytesMutex() {
    static std::mutex mutex;
    return mutex;
  }

  static std::unordered_map<std::string, DocsFileBytes>& docsFileBytesTotals() {
    static std::unordered_map<std::string, DocsFileBytes> totals;
    return totals;
  }

  static uint64_t vintBytes(uint64_t val) {
    uint64_t bytes = 1;
    while (val > 0x7f) {
      val >>= 7;
      bytes++;
    }
    return bytes;
  }

  void anchorPositionedDocBlock() {
    if (hasPositions && docs.empty()) {
      pendingBlockPosByteOff = posOutput.size();
    }
  }

  void appendPositionDeltasRaw(std::span<const int32_t> deltas) {
    while (!deltas.empty()) {
      size_t count = std::min(
          deltas.size(), Postings::POSITIONS_BLOCK_SIZE - positionCount);
      memcpy(posdeltas.data() + positionCount, deltas.data(), count * sizeof(int32_t));
      positionCount += count;
      deltas = deltas.subspan(count);
      if (positionCount == Postings::POSITIONS_BLOCK_SIZE) {
        flushPositions();
      }
    }
  }

  static void appendVint(std::vector<char>& out, uint32_t val) {
    while (val > 0x7f) {
      out.push_back((char) (val | 0x80));
      val >>= 7;
    }
    out.push_back((char) val);
  }

  static void appendVlong(std::vector<char>& out, uint64_t val) {
    while (val > 0x7f) {
      out.push_back((char) (val | 0x80));
      val >>= 7;
    }
    out.push_back((char) val);
  }

  static void appendShortLE(std::vector<char>& out, uint16_t val) {
    out.push_back((char) val);
    out.push_back((char) (val >> 8));
  }

  static void appendIntLE(std::vector<char>& out, uint32_t val) {
    out.push_back((char) val);
    out.push_back((char) (val >> 8));
    out.push_back((char) (val >> 16));
    out.push_back((char) (val >> 24));
  }

  static void appendVint15(std::vector<char>& out, uint32_t val) {
    if ((val & ~0x7fffu) == 0) {
      appendShortLE(out, (uint16_t) val);
    } else {
      appendShortLE(out, (uint16_t) (0x8000u | (val & 0x7fffu)));
      appendVint(out, val >> 15);
    }
  }

  static void appendVlong15(std::vector<char>& out, uint64_t val) {
    if ((val & ~0x7fffull) == 0) {
      appendShortLE(out, (uint16_t) val);
    } else {
      appendShortLE(out, (uint16_t) (0x8000u | (val & 0x7fffull)));
      appendVlong(out, val >> 15);
    }
  }

  static uint32_t commonPrefixLen(const char* a, uint32_t alen, const char* b, uint32_t blen) {
    uint32_t len = std::min(alen, blen);
    uint32_t prefixLen = 0;
    while (prefixLen < len && a[prefixLen] == b[prefixLen]) {
      prefixLen++;
    }
    return prefixLen;
  }

  uint32_t normForDoc(int32_t docid) const {
    return hasNorms ? norms.normForDoc(docid) : 0;
  }

  void buildImpactFrontier(uint32_t docCount, uint32_t maxTf) {
    frontierNorms.resize(0);
    frontierTfs.resize(0);
    if (!hasFreqs) return;
    if (!hasNorms) {
      frontierNorms.push_back(0);
      frontierTfs.push_back(maxTf);
      termSurface.raise(0, maxTf);
      return;
    }

    blockSurface.clear();
    for (uint32_t i = 0; i < docCount; i++) {
      uint32_t norm = normForDoc(docs[i]);
      assert(norm <= 255);
      uint32_t tf = (uint32_t) tfreqs[i];
      blockSurface.raise(norm, tf);
      termSurface.raise(norm, tf);
    }

    blockSurface.forEachFrontierPoint([&](uint32_t norm, uint32_t tf) {
      frontierNorms.push_back(norm);
      frontierTfs.push_back(tf);
    });
  }

  // Encode the Pareto frontier of a (norm -> maxTf) surface as
  // [count vint][(norm u8, tf-delta vint)*], the same staircase the L0
  // headers use. Called only for frequency-bearing terms.
  static void appendImpactFrontier(std::vector<char>& out, const NormSurface& surface) {
    uint32_t count = 0;
    surface.forEachFrontierPoint([&](uint32_t, uint32_t) { count++; });
    appendVint(out, count);
    uint32_t runningMaxTf = 0;
    surface.forEachFrontierPoint([&](uint32_t norm, uint32_t tf) {
      out.push_back((char) (uint8_t) norm);
      appendVint(out, tf - runningMaxTf);
      runningMaxTf = tf;
    });
  }

  static void appendL1ImpactFrontier(std::vector<char>& out, const NormSurface& surface,
                                     uint32_t maxTf) {
    uint32_t count = 0;
    surface.forEachFrontierPoint([&](uint32_t, uint32_t) { count++; });
    assert(count > 0);
    bool useU32 = maxTf > 65535u;
    appendVint(out, (count << 1) | (useU32 ? 1u : 0u));
    surface.forEachFrontierPoint([&](uint32_t norm, uint32_t) {
      out.push_back((char) (uint8_t) norm);
    });
    surface.forEachFrontierPoint([&](uint32_t, uint32_t tf) {
      if (useU32) {
        appendIntLE(out, tf);
      } else {
        assert(tf <= 65535u);
        appendShortLE(out, (uint16_t) tf);
      }
    });
  }

  void appendL0Header(std::vector<char>& out, uint32_t lastDoc, uint32_t base,
                      uint64_t blockByteLen, uint32_t docCount, uint64_t tfSum,
                      uint64_t posByteOff) {
    header_output.resize(0);
    assert(lastDoc >= base);
    appendVint15(header_output, lastDoc - base);
    appendVlong15(header_output, blockByteLen);
    if (hasPositions) {
      assert(tfSum >= docCount);
      uint64_t delta = tfSum - docCount;
      if (delta > UINT32_MAX) {
        throw std::overflow_error(std::format(
            "postings block tf delta exceeds UINT32_MAX for term '{}'", std::string_view(termList.back())));
      }
      appendVint(header_output, (uint32_t) delta);
      // Byte offset (from the term's position start) of the position block
      // holding this doc block's first position.  The ord within that block is
      // not stored: it is cumTf-before-block % POSITIONS_BLOCK_SIZE, which the
      // reader already tracks via the tfSum chain.
      appendVlong(header_output, posByteOff);
    }
    if (hasFreqs) {
      assert(!frontierTfs.empty());
      assert(frontierTfs.size() == frontierNorms.size());
      appendVint(header_output, (uint32_t) frontierTfs.size());
      uint32_t prevTf = 0;
      for (size_t i = 0; i < frontierTfs.size(); i++) {
        uint32_t norm = frontierNorms[i];
        uint32_t tf = frontierTfs[i];
        assert(norm <= 255);
        assert(i == 0 || norm > frontierNorms[i - 1]);
        assert(tf > prevTf);
        // norm is a SmallFloat byte (0-255): store it raw, not vint-encoded.  tf is
        // unbounded, so keep its delta (the staircase is tf-ascending) vint-encoded.
        header_output.push_back((char) (uint8_t) norm);
        appendVint(header_output, tf - prevTf);
        prevTf = tf;
      }
    }
    appendVint(out, (uint32_t) header_output.size());
    appendBytes(out, header_output.data(), header_output.size());
  }

  void appendBytes(std::vector<char>& out, const void* data, size_t len) {
    const char* src = (const char*) data;
    out.insert(out.end(), src, src + len);
  }

  void appendVlongRun(std::vector<char>& out, const std::vector<uint64_t>& values) {
    for (uint64_t val : values) {
      appendVlong(out, val);
    }
  }

  void appendVlongDeltaRun(std::vector<char>& out, const std::vector<uint64_t>& values) {
    uint64_t prev = 0;
    for (uint64_t val : values) {
      assert(val >= prev);
      appendVlong(out, val - prev);
      prev = val;
    }
  }

  void appendSVBRun(std::vector<char>& out, const std::vector<uint32_t>& values) {
    if (values.empty()) {
      return;
    }
    uint32_t count = (uint32_t) values.size();
    uint32_t keyBytes = svbKeyBytes(count);
    size_t start = out.size();
    out.resize(start + keyBytes + (size_t) count * sizeof(uint32_t));
    uint8_t* keys = (uint8_t*) out.data() + start;
    uint8_t* dataEnd = svb_encode_scalar(values.data(), keys, keys + keyBytes, count);
    out.resize((size_t) ((char*) dataEnd - out.data()));
  }

  // The flag selects a run's alternate encoding, so its run is never empty.
  void writeMetadataRunLen(size_t byteLen, bool alternate = false) {
    assert(byteLen <= (size_t) (UINT32_MAX >> 1));
    assert(!alternate || byteLen != 0);
    termOutput.writeVint((((uint32_t) byteLen) << 1u) | (uint32_t) alternate);
  }

  // Keys and position slots cost the same in both forms. Compare just the doc
  // bytes and the base vint, then encode the winning form once.
  bool appendPulsedRun(std::vector<char>& out) {
    assert(out.empty());
    uint32_t stride = hasPositions ? 2 : 1;
    bool useBase = false;
    if (pulsed.size() > stride) {
      uint32_t base = pulsed[0];
      for (size_t i = stride; i < pulsed.size(); i += stride) base = std::min(base, pulsed[i]);

      auto svbBytes = [](uint32_t value) { return (std::bit_width(value | 1u) + 7) / 8; };
      uint32_t baseBytes = (uint32_t) vintBytes(base);
      uint32_t absoluteBytes = 0;
      uint32_t basedBytes = baseBytes;
      for (size_t i = 0; i < pulsed.size(); i += stride) {
        absoluteBytes += svbBytes(pulsed[i]);
        basedBytes += svbBytes(pulsed[i] - base);
      }
      useBase = basedBytes < absoluteBytes;
      if (useBase) {
        out.reserve(baseBytes + svbKeyBytes((uint32_t) pulsed.size()) + pulsed.size() * sizeof(uint32_t));
        appendVint(out, base);
        for (size_t i = 0; i < pulsed.size(); i += stride) pulsed[i] -= base;
      }
    }
    appendSVBRun(out, pulsed);
    return useBase;
  }

  static uint32_t termMaskForCount(int nTerms) {
    assert(nTerms > 0 && nTerms <= Postings::TERMS_BLOCK_SIZE);
    return nTerms == 32 ? UINT32_MAX : ((1u << (uint32_t) nTerms) - 1u);
  }

  static bool allUInt64Equal(const std::vector<uint64_t>& values, uint64_t target) {
    for (uint64_t value : values) {
      if (value != target) {
        return false;
      }
    }
    return true;
  }

  static bool allUInt32Equal(const std::vector<uint32_t>& values, uint32_t target) {
    for (uint32_t value : values) {
      if (value != target) {
        return false;
      }
    }
    return true;
  }

  void addBlockRouting(uint32_t blockOrd, uint64_t start) {
    if (blockOrd == 0) {
      if (buildTrie) routing.add({}, 0, start);
      return;
    }

    // Block 0 uses the trie's implicit empty separator.  For later blocks, the
    // separator is the first term truncated one byte past its first mismatch
    // with the previous block's last term.  That key is strictly greater than
    // every term in the previous block and <= the first term in this block, so
    // floorBlock routes between-block gaps to the later block.
    auto [firstData, firstLen] = termList[0].unpack();
    assert(hasLastTermOfPrevBlock);
    std::string key = separatorKey(
        std::string_view(lastTermOfPrevBlock.data(), lastTermOfPrevBlockLen),
        std::string_view(firstData, firstLen));
    if (buildTrie) {
      routing.add(key, blockOrd, start);
    } else {
      result.separatorKeys.push_back(std::move(key));
      result.separatorBytes += (int64_t)result.separatorKeys.back().capacity();
    }
  }

  void rememberLastTermOfCurrentBlock() {
    auto [lastData, lastLen] = termList.back().unpack();
    assert(lastLen <= PackedTerm::MAX_LEN);
    memcpy(lastTermOfPrevBlock.data(), lastData, lastLen);
    lastTermOfPrevBlockLen = lastLen;
    hasLastTermOfPrevBlock = true;
  }

  void appendL0Block(uint32_t lastDoc, uint32_t base, uint64_t blockByteLen,
                     uint32_t docCount, uint64_t tfSum, uint32_t maxTf) {
    assert(l1GroupBlockCount >= 0 && l1GroupBlockCount < L1_PERIOD);
    l1BlockLastDocs[(size_t) l1GroupBlockCount] = lastDoc;
    l1BlockBodyOffsets[(size_t) l1GroupBlockCount] =
        (uint64_t) group_output.size();
    // Position anchor for this doc block, captured at its first startDoc.
    assert(pendingBlockPosByteOff >= locOfPositionsForTerm);
    uint64_t posByteOff = hasPositions
        ? (uint64_t) (pendingBlockPosByteOff - locOfPositionsForTerm) : 0;
    size_t headerStart = group_output.size();
    appendL0Header(group_output, lastDoc, base, blockByteLen, docCount, tfSum, posByteOff);
    docsFileBytes.l0Headers += group_output.size() - headerStart;
    appendBytes(group_output, compressed_output.data(), blockByteLen);
    l1GroupLastDoc = lastDoc;
    l1GroupBlockCount++;
    if (hasPositions) {
      l1GroupTfSum += tfSum;
    }
    if (hasFreqs) {
      l1GroupMaxTf = std::max(l1GroupMaxTf, maxTf);
      // Merge this block's frontier (still live from buildImpactFrontier) into
      // the group surface; dominated points fall out when the group frontier is
      // re-extracted at flush.
      assert(frontierTfs.size() == frontierNorms.size());
      for (size_t i = 0; i < frontierNorms.size(); i++) {
        l1GroupSurface.raise(frontierNorms[i], frontierTfs[i]);
      }
    }
    if (l1GroupBlockCount == L1_PERIOD) {
      flushL1Group();
    }
  }

  void flushL1Group() {
    if (l1GroupBlockCount == 0) {
      return;
    }
    header_output.resize(0);
    assert(checkpointStrideForTests > 0);
    uint8_t entryCount = disableL0CheckpointWrite
        ? 0
        : (uint8_t) ((l1GroupBlockCount - 1) / checkpointStrideForTests);
    header_output.push_back((char) entryCount);
    if (!disableL0CheckpointWrite) {
      [[maybe_unused]] uint32_t previousKey = 0;
      for (int32_t b = checkpointStrideForTests; b < l1GroupBlockCount;
           b += checkpointStrideForTests) {
        uint32_t key = l1BlockLastDocs[(size_t) b - 1];
        uint64_t bodyOffset = l1BlockBodyOffsets[(size_t) b];
        assert(b == checkpointStrideForTests || key > previousKey);
        assert(bodyOffset < (1u << 24));
        assert(b > 0 && b < L1_PERIOD);
        uint64_t entry = ((uint64_t) key << 32)
            | ((uint64_t) (uint32_t) b << 24) | bodyOffset;
        static_assert(std::endian::native == std::endian::little);
        size_t offset = header_output.size();
        header_output.resize(offset + sizeof(entry));
        memcpy(header_output.data() + offset, &entry, sizeof(entry));
        previousKey = key;
      }
    }
    if (hasFreqs) {
      appendL1ImpactFrontier(groupFrontiers, l1GroupSurface, l1GroupMaxTf);
    }
    using Table = PostingsGroupTable;
    Table::append<4>(groupEntries, l1GroupLastDoc);
    Table::append<5>(groupEntries, (uint64_t) (docOutput.size() - locOfDocsForTerm));
    if (hasPositions) {
      Table::append<6>(groupEntries, groupCumTf);
    }
    if (hasFreqs) Table::append<4>(groupEntries, groupFrontiers.size());
    groupCumTf += l1GroupTfSum;
    accountGroupRam();
    docOutput.write(header_output.data(), header_output.size());
    docOutput.write(group_output.data(), group_output.size());
    docsFileBytes.groupCheckpoints += header_output.size();

    group_output.resize(0);
    l1GroupBlockCount = 0;
    l1GroupTfSum = 0;
    l1GroupMaxTf = 0;
    l1BlockLastDocs.fill(0);
    l1BlockBodyOffsets.fill(0);
    l1GroupSurface.clear();
  }

  void accountGroupRam() {
    groupRam.resize((int64_t)(groupEntries.capacity() + groupFrontiers.capacity()));
  }

  void writeGroupTable() {
    int64_t start = docOutput.size();
    docOutput.write(groupFrontiers.data(), groupFrontiers.size());
    docOutput.write(groupEntries.data(), groupEntries.size());
    docsFileBytes.groupTable += (uint64_t) (docOutput.size() - start);
  }

  // number of docs for the current term
  int32_t getDocFreq() const {
    return docsFlushed + docs.size();
  }

  // total term freq (sum of tf over all docs) for the current term.  Equals the
  // total position count for fields that index positions.
  int64_t getTotalTermFreq() const {
    return ttfAcc;
  }

  // the size the docfile takes
  int32_t getDocFileSize() const {
    auto sz = docOutput.size() - locOfDocsForTerm;
    assert(sz <= UINT_MAX);
    return sz;
  }

public:
  TextWriter(PostingsWriter& postingsWriter)
  : postingsWriter(postingsWriter), streams(postingsWriter.getOutputStreams<3>()), termOutput(*streams[0]), docOutput(*streams[1]), posOutput(*streams[2])
  {
  }

  TextWriter(PostingsWriter& postingsWriter, OutputStream& termOutput,
             OutputStream& docOutput, OutputStream& posOutput)
  : postingsWriter(postingsWriter), termOutput(termOutput), docOutput(docOutput),
    posOutput(posOutput), buildTrie(false) {
  }

  TextWriter(const TextWriter&) = delete;
  int64_t positionBlocksCopied() const { return copiedPositionBlocks; }
  void boundMergeTrie() {
    routing.useScratch(postingsWriter.getDirectory().privateTemps,
        [&writer = postingsWriter](int64_t delta) { return writer.stageBytes(delta); });
  }

  ~TextWriter() {
    dropIdFilter();
  }

  void startField(SpaceOrdinal rowSpace, const PostingsWriter::IndexFieldInfo& field) {
    startField(rowSpace, field.header.name, field.header.flags, field.header.type);
  }

  void startField(SpaceOrdinal rowSpace, PackedTerm fieldName, int32_t flags, FieldType::Type fieldType) {
    if (!name.isNull()) throw std::runtime_error("startField called twice!");
    assert(!fieldName.isNull());
    space = rowSpace;
    name = fieldName;
    type = fieldType;
    this->flags = flags;
    hasFreqs = FieldType::hasFreqs(flags);
    hasPositions = FieldType::hasPositions(flags);
    hasNorms = FieldType::hasNorms(type, flags);
    termsLoc = termOutput.size();
    docsLoc = docOutput.size();
    posLoc = posOutput.size();
    numTerms = 0;
    segFlags = 0;
    docsFileBytes = {};
    dropIdFilter();
    if (fieldType == FieldType::ID && rowSpace == SpaceOrdinal::ROOT) {
      // Ranges of a partitioned merge would each see part of the keys.
      if (!buildTrie) throw std::logic_error("a root id dictionary must be written by one writer");
      // A segment holds at most one id term per root document.
      if (postingsWriter.idFilterOptions.kind != IdFilter::Kind::NONE) {
        idFilter.emplace(postingsWriter.idFilterOptions, (uint64_t)std::max(postingsWriter.getMaxDoc(SpaceOrdinal::ROOT), 1));
        idFilterRam = (int64_t)idFilter->sizeInBytes();
        postingsWriter.accountRam(idFilterRam);
      }
    }

    lastTermOfPrevBlockLen = 0;
    hasLastTermOfPrevBlock = false;

    startTermBlock();
  }

  void collectFrequentTerms(int32_t docsWithField) {
    assert(type == FieldType::TEXT && hasPositions && numTerms == 0);
    if (docsWithField > 0) {
      summaryDocs = docsWithField;
      summaryCutoff = field_parts::frequentTermLocalCutoff(docsWithField);
    }
  }

  // Currently only called for a full block of positions.
  // TODO: move to .cpp unless we template this class... allows for removal of the associated include files
  void flushPositions() {
    if (!positionCount) {
      return;
    }
    compressed_output.resize(Postings::POSITIONS_BLOCK_SIZE * sizeof(int32_t) + 1024);
    uint32_t compressedSize = compressed_output.size(); // this gets changed to the actual size
    IndexCodec::posCodec.encodeBlock(reinterpret_cast<uint32_t *>(posdeltas.data()), positionCount, compressed_output.data(),
                                  compressedSize);
    posOutput.write(compressed_output.data(), compressedSize);

    positionCount = 0;
  }

  // TODO: move to .cpp unless we template this class
  void flushDocs() {
    assert(docs.size() == tfreqs.size());

    if (docs.empty()) {
      return;
    }

    assert(docs.back() < postingsWriter.getMaxDoc(space)); // sanity check to ensure we didn't go over provided maxDoc
    assert(docs.size() == Postings::DOCS_BLOCK_SIZE);

    // NOTE: LuxirPFORd (docCodec) applies the adjacent delta itself, in place,
    // so we pass the raw (monotonic) doc ids. encodeBlock handles exactly one
    // DOCS_BLOCK_SIZE block.  The block's first id is coded as a delta from the
    // previous block's last id (cross-block base); capture this block's last id
    // first, since encodeBlock deltas `docs` in place.
    const uint32_t base = prevDocBlockLast;
    const uint32_t lastDoc = (uint32_t) docs.back();
    uint64_t tfSum = 0;
    uint32_t maxTf = 0;
    if (hasFreqs) {
      for (auto tf : tfreqs) {
        if (hasPositions) {
          tfSum += (uint32_t) tf;
        }
        maxTf = std::max(maxTf, (uint32_t) tf);
      }
    }
    buildImpactFrontier(Postings::DOCS_BLOCK_SIZE, maxTf);

    // Doc-part encoding decision (token byte + body; see Postings::DOC_BLOCK_*
    // and the postings reader). Dense blocks store doc ids as a bitset over (base, lastDoc]
    // instead of PFor deltas, and a fully consecutive block stores nothing at
    // all. Storage rule as in Lucene: the bitset wins whenever it costs no more
    // than the next-larger packed width, biasing ties toward the bitset (its
    // word-OR count fill and cheaper decode are worth it).
    // docBase = the doc id bit 0 of the bitset form maps to. The term's first
    // block has no previous doc and docid 0 is legal, so its span starts AT the
    // (zero) base; later blocks start one past the previous block's last id.
    // A flushed block's last doc is >= DOCS_BLOCK_SIZE - 1 > 0, so base == 0
    // identifies the first block (mirrors the reader's docOrd == 0 test).
    const uint32_t docBase = base + (base == 0 ? 0 : 1);
    const uint32_t spanBits = lastDoc - docBase + 1;
    assert(spanBits >= (uint32_t) Postings::DOCS_BLOCK_SIZE);
    uint32_t deltaOr = (uint32_t) docs[0] - base;
    for (size_t i = 1; i < docs.size(); i++) {
      deltaOr |= (uint32_t) (docs[i] - docs[i - 1]);
    }
    const uint32_t bitsPerValue = 32 - (uint32_t) std::countl_zero(deltaOr | 1);
    const uint32_t numWords = (spanBits + 63) / 64;

    compressed_output.resize(2 * (Postings::DOCS_BLOCK_SIZE * sizeof(int32_t) + 1024));
    uint32_t blockByteLen;
    if (spanBits == (uint32_t) Postings::DOCS_BLOCK_SIZE) {
      compressed_output[0] = Postings::DOC_BLOCK_CONTIGUOUS;
      blockByteLen = 1;
    } else if (std::min(32u, bitsPerValue + 1) * (uint32_t) Postings::DOCS_BLOCK_SIZE <= numWords * 64) {
      compressed_output[0] = Postings::DOC_BLOCK_PACKED;
      termPackedBlockCount++;
      uint32_t compressedSize = (uint32_t) compressed_output.size() - 1; // this gets changed to the actual size
      IndexCodec::docCodec.encodeBlock(reinterpret_cast<uint32_t *>(docs.data()), docs.size(), compressed_output.data() + 1,
                                    compressedSize, base);
      blockByteLen = 1 + compressedSize;
    } else {
      assert(numWords <= 63);
      compressed_output[0] = (char) (int8_t) -(int32_t) numWords;
      uint64_t words[64];
      memset(words, 0, numWords * 8);
      for (auto d : docs) {
        const uint32_t s = (uint32_t) d - docBase;
        words[s >> 6] |= 1ULL << (s & 63);
      }
      memcpy(compressed_output.data() + 1, words, numWords * 8);
      blockByteLen = 1 + numWords * 8;
    }

    docsFileBytes.fullDocs += blockByteLen;

    //
    // now the term freqs (omitted entirely for DOCS-only fields), stored as
    // tf - 1 so that a block of all-1 tfs packs to zero bits; readers restore
    // them with LuxirPFOR::decodeBlockPlusOne
    //
    if (hasFreqs) {
      uint32_t tfMinusOne[Postings::DOCS_BLOCK_SIZE];
      for (size_t i = 0; i < Postings::DOCS_BLOCK_SIZE; i++) {
        assert(tfreqs[i] >= 1);
        tfMinusOne[i] = (uint32_t) tfreqs[i] - 1;
      }
      uint32_t compressedSize = (uint32_t) compressed_output.size() - blockByteLen; // this gets changed to the actual size
      IndexCodec::tfreqCodec.encodeBlock(tfMinusOne, Postings::DOCS_BLOCK_SIZE, compressed_output.data() + blockByteLen,
                                      compressedSize);
      blockByteLen += compressedSize;
      docsFileBytes.fullFreqs += compressedSize;
    }

    appendL0Block(lastDoc, base, blockByteLen, Postings::DOCS_BLOCK_SIZE, tfSum, maxTf);
    prevDocBlockLast = lastDoc;

    docsFlushed += docs.size();
    docs.resize(0);
    tfreqs.resize(0);
  }


  // Have a different set of methods depending on the field type?
  // For example things could be much simpler if not indexing positions.


  // called starting a new field, or after flushing a term block.
  void startTermBlock() {
    termList.resize(0);
    termDocsSizes.resize(0);
    termPackedBlocks.resize(0);
    termGroupFrontierBytes.clear();
    termDocFreqs.resize(0);
    termTtfCodes.resize(0);
    termPosOffsets.resize(0);
    termImpactRun.resize(0);
    pulsed.resize(0);
    termPulsedMask = 0;
    locOfPositionsForTermBlock = posOutput.size();
    locOfDocsForTermBlock = docOutput.size();
  }

  // Term block on-disk format.  This writer is the authority; see
  // TermsEnum::readTermBlock/readNextTermInBlock for the matching reader.
  //
  // A field's terms stream contains a sequence of fixed-size term blocks
  // (except the last block).  Each block is laid out as:
  //
  //   header:
  //     [firstTerm: PackedTerm]
  //       The first term is stored whole.  Terms 1..n-1 are front-coded below.
  //     [docsLocDelta: vlong]
  //       Offset of this block's docs region from the run's docs start.
  //     [posLocDelta: vlong, only when the field indexes positions]
  //       Offset of this block's positions region from the run's positions start.
  //     [blockPrefixLen: u8]
  //       lcp(first term, last term).  These bytes are factored out of every
  //       in-block suffix and restored from the previous materialized term.
  //     [pulsedMaskCode: u8][pulsedMask: u32 little-endian, code 2 only]
  //       Bit i of the mask is set when term i is pulsed (Postings::pulses):
  //       its single doc, and its position when it has only one, are stored
  //       in the pulsed metadata run instead of occupying bytes in the docs
  //       stream.  Code 0 (PULSED_MASK_NONE): no term is pulsed.  Code 1
  //       (PULSED_MASK_ALL): every term in the block is pulsed, the common
  //       ID-field block.  Code 2 (PULSED_MASK_EXPLICIT): the mask follows.
  //     [suffixBytesTotal: vint]
  //       Total bytes in the dense suffix blob.  This lets the reader find the
  //       metadata section on block entry without summing suffix lengths.
  //
  //   term scan section:
  //     [hashes: n x u8]
  //       One low byte of XXH3 per term, used to reject most seekExact misses
  //       before materializing term bytes.
  //     [prefixLen: (n-1) x raw u8]
  //     [suffixLen: (n-1) x raw u8]
  //       For term i > 0, prefixLen is measured against the previous term
  //       after removing blockPrefixLen from both terms.  suffixLen is the
  //       remaining byte count.  The first term is the header firstTerm.
  //     [suffix blob: suffixBytesTotal bytes]
  //       Dense concatenation of suffix bytes for terms 1..n-1.
  //
  //   metadata section:
  //     Each sub-run begins with a vint code: (byteLen << 1) | encodingFlag.
  //     Code 0 (byteLen 0, flag 0) is claimed as an all-default run marker.
  //     Flag 1 selects the pulsed run's base encoding
  //     and always comes with a nonzero byteLen.  The byte-length vints are
  //     written first for every run, followed by the non-default run bytes in
  //     the same order:
  //
  //     [docsSize lengths/code][packedBlocks lengths/code][groupFrontiers lengths/code?]
  //     [df lengths/code]
  //     [ttfCode lengths/code?]
  //     [posOff lengths/code?][termImpact lengths/code?][pulsed lengths/code]
  //     [docsSize: vlong run]
  //       One docs byte length per term. A term starts at the sum of prior
  //       lengths in this block. Pulsed terms have length zero and an
  //       all-pulsed block omits the run.
  //     [packedBlocks: StreamVByte run]
  //       Number of full doc blocks encoded with DOC_BLOCK_PACKED for every
  //       term in the block.  Pulsed terms and tail blocks are 0.
  //       Default: every value is 0.
  //     [groupFrontiers: StreamVByte run, only when the field indexes freqs]
  //       Bytes of packed group frontiers, only for terms with an L1 group.
  //       Empty when no term in the block has a group.
  //     [df: StreamVByte run]
  //       docFreq for every term in the block.
  //       Default: every value is 1.
  //     [ttfCode: vlong run, only when the field indexes freqs]
  //       totalTermFreq - docFreq for every term.
  //       Default: every value is 0.
  //     [posOff: delta vlong run, only when the field indexes positions]
  //       n start offsets within this block's positions region, then its end:
  //       term i's external positions are [posOff_i, posOff_(i+1)). A pulsed
  //       term with one inline position has an empty extent; a pulsed term
  //       with ttf > 1 keeps its positions in the stream like any other term.
  //       Default: all n + 1 offsets are 0, so the block has no external positions.
  //     [termImpact: frontier run, only when the field indexes freqs]
  //       The (norm, maxTf) Pareto frontier as [count vint][(norm u8, tf-delta vint)*],
  //       the stored source for a scorer's global max score. Fields without norms
  //       use norm 0, so each frontier has a single point. Never default-coded.
  //     [pulsed: optional vint base, then a StreamVByte run]
  //       Values for pulsed terms only, in term order.  Each pulsed term stores
  //       its doc, and also a pos slot when positions are indexed: the
  //       position delta when ttf == 1, else 0 (its positions are in the
  //       positions stream).  The value index for term i is
  //       popcount(pulsedMask below bit i), scaled by the per-term value count.
  //       Flag 1 prefixes the minimum pulsed doc as a vint and stores each
  //       doc minus that base. Position slots stay raw in both forms.
  //
  // The layout is column-stride on purpose.  Term scans, seekCeil, fuzzy
  // enumeration, and most miss paths need only hashes, lengths, and suffix
  // bytes.  Term stats decode as tier 1 (df/ttfCode), and postings-open
  // metadata decodes as tier 2 (docsSize/packedBlocks/posOff/pulsed), both
  // lazily in TermsEnum.  Per-doc tf values are not stored here: they are
  // scoring data block-encoded alongside doc ids in the docs stream and
  // remain part of the postings payload.
  void flushTerms(bool endingField) {
    if (termList.empty()) return;
    auto& termBlockOffsets = result.termBlockOffsets;
    auto& runs = result.runs;
    if (!Postings::fitsTermBlocks(termBlockOffsets.size(), 1)) {
      throw std::length_error(Postings::TERM_BLOCK_LIMIT_ERROR);
    }

    auto blockOrd = (uint32_t)termBlockOffsets.size();
    auto blockStart = termOutput.size();
    auto dictionaryStart = blockStart - termsLoc;
    // The block is nonempty. Its postings bases were captured before its first term.
    if (runs.empty() || dictionaryStart - termBlockOffsets[runs.back().blockOrd] > runSplitBytes) {
      runs.push_back({(int32_t)numTerms, (int32_t)blockOrd,
          (uint64_t)(locOfDocsForTermBlock - docsLoc), (uint64_t)(locOfPositionsForTermBlock - posLoc)});
    }
    const auto& run = runs.back();
    termBlockOffsets.push_back(dictionaryStart);
    addBlockRouting(blockOrd, dictionaryStart);
    // A range adds a string every block. Batch those charges until hand-off.
    int64_t indexBytes = result.indexBytes();
    if (buildTrie || indexBytes - blockIndexRam.size() >= 4096) blockIndexRam.resize(indexBytes);

    numTerms += termList.size();

    int nTerms = termList.size();
    assert((int)termDocsSizes.size() == nTerms);
    assert((int)termPackedBlocks.size() == nTerms);
    assert((int)termDocFreqs.size() == nTerms);
    assert((int)termTtfCodes.size() == nTerms);
    if (hasPositions) {
      termPosOffsets.push_back((uint64_t) (posOutput.size() - locOfPositionsForTermBlock));
    }
    assert(!hasPositions || (int)termPosOffsets.size() == nTerms + 1);

    TermRef reference = termList[0];
    auto [firstData, firstLen] = reference.unpack();
    auto [lastData, lastLen] = termList.back().unpack();
    // Stitch uses the partition's first term to build its separator.
    if (blockOrd == 0) {
      result.firstTerm.assign(firstData, firstLen);
    }
    uint32_t blockPrefixLen = commonPrefixLen(firstData, firstLen, lastData, lastLen);
    assert(blockPrefixLen <= UINT8_MAX);

    std::vector<char> prefixLens;
    std::vector<char> suffixLens;
    std::vector<char> suffixBlob;
    prefixLens.reserve((size_t) std::max(0, nTerms - 1));
    suffixLens.reserve((size_t) std::max(0, nTerms - 1));
    suffixBlob.reserve((size_t) nTerms * 8);

    auto [refdata, reflen] = reference.unpack();
    for (int i=1; i<nTerms; i++) {
      auto term = termList[i];
      auto [tdata, tlen] = term.unpack();
      assert(blockPrefixLen <= reflen);
      assert(blockPrefixLen <= tlen);
      assert(memcmp(firstData, tdata, blockPrefixLen) == 0);

      const char* refSuffix = refdata + blockPrefixLen;
      const char* termSuffix = tdata + blockPrefixLen;
      uint32_t refSuffixLen = reflen - blockPrefixLen;
      uint32_t termSuffixLen = tlen - blockPrefixLen;
      uint32_t prefixLen = commonPrefixLen(refSuffix, refSuffixLen, termSuffix, termSuffixLen);
      uint32_t suffixLen = termSuffixLen - prefixLen;
      assert(suffixLen > 0);
      assert(prefixLen <= UINT8_MAX);
      assert(suffixLen <= UINT8_MAX);
      assert(prefixLen == refSuffixLen || refSuffix[prefixLen] != termSuffix[prefixLen]);

      prefixLens.push_back((char) prefixLen);
      suffixLens.push_back((char) suffixLen);
      appendBytes(suffixBlob, termSuffix + prefixLen, suffixLen);

      refdata = tdata;
      reflen = tlen;
    }

    // Header: first term, postings block offsets, block-prefix length,
    // pulsed mask, and total suffix blob bytes.  The total lets the reader
    // locate metadata lazily without summing suffixLens on miss-only visits.
    termOutput.writePackedTerm(reference);
    termOutput.writeVlong(locOfDocsForTermBlock - docsLoc - run.docsStart);
    if (hasPositions) {
      termOutput.writeVlong(locOfPositionsForTermBlock - posLoc - run.positionsStart);
    }
    termOutput.write((char) blockPrefixLen);
    bool allPulsed = termPulsedMask == termMaskForCount(nTerms);
    if (termPulsedMask == 0) {
      termOutput.write((char) Postings::PULSED_MASK_NONE);
    } else if (allPulsed) {
      termOutput.write((char) Postings::PULSED_MASK_ALL);
    } else {
      termOutput.write((char) Postings::PULSED_MASK_EXPLICIT);
      termOutput.write(&termPulsedMask, sizeof(termPulsedMask));
    }
    termOutput.writeVint((uint32_t) suffixBlob.size());

    // now write hashes of the terms; an id filter takes the whole hash
    for (int i=0; i<nTerms; i++) {
      auto term = termList[i];
      auto hash = IdFilter::hash({term.data(), term.size()});
      termOutput.write((char)hash);
      if (idFilter) idFilter->add(hash);
    }

    termOutput.write(prefixLens.data(), prefixLens.size());
    termOutput.write(suffixLens.data(), suffixLens.size());
    termOutput.write(suffixBlob.data(), suffixBlob.size());

    std::vector<char> docsSizeRun;
    std::vector<char> packedBlocksRun;
    std::vector<char> groupFrontierRun;
    std::vector<char> dfRun;
    std::vector<char> ttfRun;
    std::vector<char> posOffRun;
    std::vector<char> pulsedRun;
    assert(std::accumulate(termDocsSizes.begin(), termDocsSizes.end(), uint64_t{0})
           == (uint64_t) (docOutput.size() - locOfDocsForTermBlock));
    if (!allPulsed) appendVlongRun(docsSizeRun, termDocsSizes);
    appendSVBRun(packedBlocksRun, termPackedBlocks);
    appendSVBRun(dfRun, termDocFreqs);
    if (hasFreqs) {
      appendVlongRun(ttfRun, termTtfCodes);
    }
    if (hasPositions) {
      appendVlongDeltaRun(posOffRun, termPosOffsets);
    }
    bool pulsedHasBase = appendPulsedRun(pulsedRun);

    if (!termGroupFrontierBytes.empty()) appendSVBRun(groupFrontierRun, termGroupFrontierBytes);
    bool packedBlocksDefault = allUInt32Equal(termPackedBlocks, 0);
    bool dfDefault = allUInt32Equal(termDocFreqs, 1);
    bool ttfDefault = allUInt64Equal(termTtfCodes, 0);
    bool posOffDefault = hasPositions && allUInt64Equal(termPosOffsets, 0);

    writeMetadataRunLen(docsSizeRun.size());
    writeMetadataRunLen(packedBlocksDefault ? 0 : packedBlocksRun.size());
    if (hasFreqs) writeMetadataRunLen(groupFrontierRun.size());
    writeMetadataRunLen(dfDefault ? 0 : dfRun.size());
    if (hasFreqs) {
      writeMetadataRunLen(ttfDefault ? 0 : ttfRun.size());
    }
    if (hasPositions) {
      writeMetadataRunLen(posOffDefault ? 0 : posOffRun.size());
    }
    if (hasFreqs) {
      writeMetadataRunLen(termImpactRun.size());
    }
    writeMetadataRunLen(pulsedRun.size(), pulsedHasBase);

    termOutput.write(docsSizeRun.data(), docsSizeRun.size());
    if (!packedBlocksDefault) {
      termOutput.write(packedBlocksRun.data(), packedBlocksRun.size());
    }
    if (hasFreqs) termOutput.write(groupFrontierRun.data(), groupFrontierRun.size());
    if (!dfDefault) {
      termOutput.write(dfRun.data(), dfRun.size());
    }
    if (hasFreqs && !ttfDefault) {
      termOutput.write(ttfRun.data(), ttfRun.size());
    }
    if (hasPositions && !posOffDefault) {
      termOutput.write(posOffRun.data(), posOffRun.size());
    }
    if (hasFreqs) {
      termOutput.write(termImpactRun.data(), termImpactRun.size());
    }
    termOutput.write(pulsedRun.data(), pulsedRun.size());
    if (termOutput.size() - blockStart > Postings::MAX_TERM_BLOCK_BYTES) {
      throw std::length_error("encoded term block exceeds the block size bound");
    }

    [[maybe_unused]] uint32_t pulsedTerms = std::popcount(termPulsedMask);
    assert(pulsed.size() == (size_t)pulsedTerms * (hasPositions ? 2u : 1u));
    rememberLastTermOfCurrentBlock();

    if (!endingField) {
      startTermBlock();
    }
  }


  /// The term is copied into block-local storage and only needs to be valid for the
  /// duration of this call.
  // returns 1-based ordinal of term in this field
  int64_t startTerm(TermRef term) {
    groupEntries.clear();
    groupFrontiers.clear();
    groupCumTf = 0;
    docsFlushed = 0;
    termPackedBlockCount = 0;
    ttfAcc = 0;
    prevDocBlockLast = 0;  // each term's first doc block starts from base 0
    l1GroupLastDoc = 0;
    l1GroupBlockCount = 0;
    l1GroupTfSum = 0;
    l1GroupMaxTf = 0;
    l1BlockLastDocs.fill(0);
    l1BlockBodyOffsets.fill(0);
    l1GroupSurface.clear();
    group_output.resize(0);
    termSurface.clear();
    locOfPositionsForTerm = posOutput.size();
    pendingBlockPosByteOff = locOfPositionsForTerm;
    locOfDocsForTerm = docOutput.size();
    PackedTerm stored(termBytes.data() + termList.size() * PackedTerm::MAX_BYTES);
    term.copyTo(stored);
    termList.push_back(stored);
    return numTerms + (int64_t)termList.size();
  }

  template<bool ReportFrequency = false>
  auto endTerm(TermRef term) {
    unused(term);
    auto docfreq = getDocFreq();
    // For fields that don't index freqs, ttf is *defined* as docfreq (each doc counts
    // once); the real occurrence count isn't stored and the reader reports docfreq, so
    // term-level and field-level (sumTotalTermFreq) stats must use the same definition.
    auto totalTermFreq = hasFreqs ? ttfAcc : (int64_t) docfreq;
    sumTotalTermFreq += totalTermFreq;
    if (docs.size() > 0) {
      assert(docs.back() < postingsWriter.getMaxDoc(space)); // sanity check to ensure we didn't go over provided maxDoc
    }
    if (totalTermFreq == 0) {
      // term with no documents, remove term we just added
      termList.pop_back();
      if constexpr (ReportFrequency) return std::pair((int64_t)0, sumTotalTermFreq);
      else return;
    }
    if (summaryDocs) checkFrequentOrdinalCount(numTerms + (int64_t)termList.size());
    if (docfreq >= summaryCutoff) {
      auto& terms = result.frequentTerms;
      if (!(terms.size() & 4095) && oneapi::tbb::is_current_task_group_canceling()) {
        throw std::runtime_error("frequent term collection cancelled");
      }
      if (terms.size() == terms.capacity()) {
        if (!result.frequentRam) result.frequentRam = std::make_unique<PostingsWriter::StagedRam>(postingsWriter);
        auto capacity = std::max<size_t>(4, terms.capacity() * 2);
        result.frequentRam->resize((int64_t) (capacity * sizeof(field_parts::FrequentTerm)));
        terms.reserve(capacity);
      }
      terms.push_back({(uint32_t)(numTerms + (int64_t)termList.size() - 1), (uint32_t)docfreq});
    }
    // Only terms that reach the dictionary can stand in for long values.
    if (PackedTerm::mayBeFitted(std::string_view(termList.back()))) segFlags = FieldSegmentFlags::MAY_HAVE_FITTED;
    // A single-doc term is pulsed: its doc (and its position when it has only
    // one) live in the term dictionary, so it writes nothing to the docs
    // stream.  Its tf is the ttf the dictionary stores anyway.  Every other
    // term writes its unblocked position deltas to the positions stream.
    bool pulse = Postings::pulses(docfreq);
    bool inlinePosition = pulse && hasPositions && totalTermFreq == 1;
    if (hasPositions && !inlinePosition) {
      // TODO: possibly block encode positions across terms?  For that we would want ttf encoded in the terms dict (or could also store sum of all prev in docs file)
      //       Downside to this is that it could hurt block compression to mix terms (small + big deltas mixed)
      for (auto posDelta : std::span(posdeltas).first(positionCount)) {
        // TODO: try group varint
        posOutput.writeVint(posDelta);
      }
    }

    if (pulse) {
      assert(getDocFileSize()==0 && docs.size()==1 && tfreqs.size()==1);
      assert(!inlinePosition || positionCount == 1);
      int32_t blockTermOrd = (int32_t) termList.size() - 1;
      assert(blockTermOrd >= 0 && blockTermOrd < Postings::TERMS_BLOCK_SIZE);
      termPulsedMask |= 1u << (uint32_t) blockTermOrd;
      docsFileBytes.pulsedTerms++;
      if (hasFreqs) {
        // single-doc term: exact one-point frontier from its norm and tf
        termSurface.clear();
        termSurface.raise(normForDoc(docs[0]), (uint32_t) totalTermFreq);
      }
      // The doc, plus a position slot when positions are indexed, goes in
      // the pulsed run: the position delta when it is the only one, else 0
      // (the positions are in the positions stream).
      pulsed.push_back((uint32_t) docs[0]);
      if (hasPositions) {
        pulsed.push_back(inlinePosition ? (uint32_t) posdeltas[0] : 0u);
      }
      docsFlushed += docs.size();
      docs.resize(0);
      tfreqs.resize(0);
    } else {
      // Finish docs (and, for fields that index them, term freqs) that were not block encoded.
      // The tail block follows its own L0 header in the term's last L1 group,
      // except for a term with no full block, which writes the tail body alone.
      // The tail is a PackedTail block (see luxir/codec/PackedTail.h): one
      // widths byte, then the docs as gap - 1 and, for fields with freqs, the
      // tfs as tf - 1, tightly bit-packed.  A tail whose tfs are all 1 stores
      // no tf bits.
      assert(docs.size() == tfreqs.size());
      const uint32_t n = (uint32_t) docs.size();
      if (n > 0) {
        assert(n <= PackedTail::MAX_VALUES);
        // Gap base: the last doc of the last full block, or -1 for a term
        // without one, so its first doc (which may be 0) is coded as is.
        const uint32_t base = prevDocBlockLast;
        const uint32_t prevDoc = docsFlushed == 0 ? UINT32_MAX : base;
        const uint32_t lastDoc = (uint32_t) docs.back();
        uint64_t tfSum = 0;
        uint32_t maxTf = 0;
        if (hasFreqs) {
          for (auto tf : tfreqs) {
            if (hasPositions) {
              tfSum += (uint32_t) tf;
            }
            maxTf = std::max(maxTf, (uint32_t) tf);
          }
        }
        buildImpactFrontier(n, maxTf);
        compressed_output.resize(PackedTail::MAX_BYTES);
        uint32_t tailBytes = PackedTail::encode(docs.data(), hasFreqs ? tfreqs.data() : nullptr,
                                                n, prevDoc, (uint8_t*) compressed_output.data());
        compressed_output.resize(tailBytes);
        // The tf bits share the stream's last doc byte; count whole tf bytes.
        uint32_t tfBytes = n * PackedTail::readHeader((const uint8_t*) compressed_output.data()).tfBits / 8;
        docsFileBytes.tailDocs += tailBytes - tfBytes;
        docsFileBytes.tailFreqs += tfBytes;
        if (docsFlushed == 0) {
          // A term without a full block writes its tail body alone: no L1
          // or L0 header.  Every header field is derivable from the term
          // dictionary (the body length from docsSize, the tf sum from ttf,
          // the positions offset is 0, the impacts are the term frontier),
          // and with a single block there is nothing to skip to.
          docOutput.write(compressed_output.data(), compressed_output.size());
        } else {
          appendL0Block(lastDoc, base, compressed_output.size(), n, tfSum, maxTf);
        }
        prevDocBlockLast = lastDoc;
      }
      docsFlushed += docs.size();
      docs.resize(0);
      tfreqs.resize(0);
      flushL1Group();
      if (docfreq < Postings::DOCS_BLOCK_SIZE) {
        docsFileBytes.tailOnlyTerms++;
      } else {
        docsFileBytes.blockTerms++;
      }
    }
    positionCount = 0;

    sumDocFreq += docfreq;  // docfreq computed at the top of endTerm
    uint64_t ttfCode = 0;
    if (hasFreqs) {
      ttfCode = (uint64_t) (totalTermFreq - docfreq);
    }
    termDocFreqs.push_back((uint32_t) docfreq);
    termTtfCodes.push_back(ttfCode);
    if (hasPositions) {
      // offset from start of positions in term dict block.  Readers ignore it
      // for a pulsed term whose only position is inlined.
      termPosOffsets.push_back((uint64_t) (locOfPositionsForTerm - locOfPositionsForTermBlock));
    }
    if (hasFreqs) {
      appendImpactFrontier(termImpactRun, termSurface);
    }
    assert(groupEntries.size() == (size_t) PostingsGroupTable::groupCount(docfreq)
        * PostingsGroupTable::entryBytes(hasFreqs, hasPositions));
    if (!groupEntries.empty()) writeGroupTable();
    termPackedBlocks.push_back(termPackedBlockCount);
    if (!groupFrontiers.empty()) termGroupFrontierBytes.push_back((uint32_t) groupFrontiers.size());
    termDocsSizes.push_back((uint64_t) (docOutput.size() - locOfDocsForTerm));

    if (termList.size() == Postings::TERMS_BLOCK_SIZE) {
      flushTerms(false);
    }
    if constexpr (ReportFrequency) return std::pair(totalTermFreq, sumTotalTermFreq);
  }

private:
  void finishBlocks() {
    flushTerms(true);

    if (numTerms != 0) {
      result.lastTerm.assign(lastTermOfPrevBlock.data(), lastTermOfPrevBlockLen);
    }
    result.sumDocFreq = sumDocFreq;
    result.sumTotalTermFreq = sumTotalTermFreq;
    result.dictionaryBytes = termOutput.size() - termsLoc;
    result.docsBytes = (uint64_t) (docOutput.size() - docsLoc);
    result.posBytes = (uint64_t) (posOutput.size() - posLoc);
    result.nTerms = numTerms;
    result.nBlocks = (int32_t) result.termBlockOffsets.size();
    result.segFlags = segFlags;
    assert((result.nTerms == 0) == (result.nBlocks == 0));
    assert(docsFileBytes.total() == result.docsBytes);
    if (collectDocsFileBytes.load(std::memory_order_relaxed)) {
      std::lock_guard lock(docsFileBytesMutex());
      docsFileBytesTotals()[std::string((std::string_view) name)] += docsFileBytes;
    }
    docsFileBytes = {};
  }

public:
  RangeResult finishRange() {
    assert(!buildTrie);
    finishBlocks();
    blockIndexRam.resize(0);  // The range's retained guard takes over at return.
    return std::move(result);
  }

  // Offsets are field-relative. The following trie supplies the packed table's
  // read slack, and both together supply the last dictionary block's SVB slack.
  static field_parts::Terms finishDictionary(
      PostingsWriter& writer, OutputStreamPtr&& stream, uint64_t start,
      DictionaryRouting& routing, auto&& appendOffsets) {
    auto& out = *stream;
    auto dictionaryBytes = out.size() - start;
    auto bits = field_parts::Terms::blockOffsetWidth(dictionaryBytes, routing.blockCount());
    LinearPack::Writer offsets(out, bits);
    appendOffsets(offsets);
    auto tableBytes = offsets.finish(false);
    assert(tableBytes == LinearPack::packedByteSize(routing.blockCount(), bits));
    auto [root, trieBytes] = routing.writeTrie(out);
    uint64_t suffixBytes = tableBytes + trieBytes;
    size_t pad = suffixBytes < SVB_OVERREAD_PAD ? SVB_OVERREAD_PAD - suffixBytes : 0;
    static constexpr char zeros[SVB_OVERREAD_PAD] = {};
    if (pad) out.write(zeros, pad);
    assert(suffixBytes + pad >= SVB_OVERREAD_PAD);
    auto guideBytes = routing.finishGuide(out, dictionaryBytes, suffixBytes + pad);
    auto slice = writer.finishStream(std::move(stream));
    return {slice.location.addOffset(start), dictionaryBytes, trieBytes + pad, root, {}, (uint32_t)guideBytes};
  }

  // Stores the runs and dictionary bounds after the associated streams have locations.
  static void finishTermRuns(PostingsWriter& writer, WrittenTerms& written,
                             std::span<const field_parts::TermRun> runs, FieldType::Type type,
                             FieldType::flag_type flags, std::string_view first, std::string_view last) {
    written.terms.runs = writer.copyTermRuns(runs);
    if (field_parts::boundsKind(type, flags) == field_parts::BoundsKind::DICTIONARY) {
      written.bounds = writer.dictionaryBounds(first, last, type);
    }
  }

  // Finishes the serial field's dictionary and posting streams.
  [[nodiscard]] WrittenTerms endField() {
    assert(buildTrie);
    finishBlocks();

    WrittenTerms written{{result.nTerms, result.sumDocFreq, result.sumTotalTermFreq},
                         {}, result.segFlags};
    if (summaryDocs) {
      FrequentTermsOutput output(postingsWriter, summaryDocs);
      output.append(result.frequentTerms, 0);
      written.frequentTerms = output.finish();
    }
    if (result.nTerms == 0) {
      assert(result.termBlockOffsets.empty());
      if (type == FieldType::ID && space == SpaceOrdinal::ROOT) {
        postingsWriter.idRange = IdRange{};
        postingsWriter.idDictionaryBlocks = 0;
      }
      dropIdFilter();
      return written;
    }

    written.terms = finishDictionary(postingsWriter, std::move(streams[0]), termsLoc, routing,
        [&](LinearPack::Writer& offsets) {
          for (auto offset : result.termBlockOffsets) offsets.append(offset);
          std::vector<uint64_t>().swap(result.termBlockOffsets);
          blockIndexRam.resize(result.indexBytes());
        });
    auto docs = postingsWriter.finishNonemptyStream(std::move(streams[1]));
    auto positions = postingsWriter.finishNonemptyStream(std::move(streams[2]));
    std::vector<field_parts::TermRun> fieldRuns;
    fieldRuns.reserve(result.runs.size());
    result.appendRuns(fieldRuns, 0, 0, docs, positions);
    std::vector<RunStart>().swap(result.runs);
    blockIndexRam.resize(0);
    finishTermRuns(postingsWriter, written, fieldRuns, type, flags, result.firstTerm, result.lastTerm);
    if (type == FieldType::ID && space == SpaceOrdinal::ROOT) {
      const auto& bounds = std::get<field_parts::DictionaryBounds>(written.bounds);
      assert(bounds.lowerMode == field_parts::DictionaryBounds::Lower::EXACT
             && bounds.upperMode == field_parts::DictionaryBounds::Upper::INCLUSIVE);
      postingsWriter.idRange = IdRange{std::string(std::string_view(bounds.lower)), std::string(std::string_view(bounds.upper)), false};
      postingsWriter.idDictionaryBlocks = result.nBlocks;
      if (idFilter) written.idFilter = finishIdFilter(result.nTerms);
    }
    return written;
  }

private:
  // Writes the filter as its own slice. Every dictionary term is exactly one key.
  field_parts::Slice finishIdFilter(int64_t terms) {
    assert(idFilter);
    if (idFilter->numKeys() != (uint64_t)terms) throw std::logic_error("id filter keys differ from dictionary terms");
    // A static filter builds only now; charge what it holds meanwhile.
    auto building = (int64_t)idFilter->finishBytes();
    postingsWriter.accountRam(building);
    idFilterRam += building;
    auto bytes = idFilter->finish();
    auto stream = postingsWriter.getOutputStream();
    stream->write(bytes.data(), bytes.size());
    auto slice = postingsWriter.finishStream(std::move(stream));
    dropIdFilter();
    return slice;
  }

  void dropIdFilter() noexcept {
    if (!idFilter) return;
    postingsWriter.accountRam(-idFilterRam);
    idFilterRam = 0;
    idFilter.reset();
  }

public:

  void startDoc(int32_t doc) {
    unused(doc);
    curTf = 0;

    // This doc starts a new doc block: anchor the block to the position stream
    // before any of the doc's positions are added.  (All positioned paths -
    // Inverter's pushDocs and the merger's addDocsPos - route through here.)
    anchorPositionedDocBlock();
  }

  // Record a doc with a known term freq and no positions.  Positionless fields (string/id,
  // freq-only, and the positionless merge path) call this directly, since they already know
  // the freq and don't need the per-occurrence startDoc/addPositionDelta/endDoc dance.
  // endDoc() routes the position-streaming path here with its accumulated occurrence count.
  // tf is stored only when the field indexes freqs; for DOCS-only fields any tf>0 just
  // records the doc (its ttf is defined as docfreq).
  void addDoc(int32_t docid, int32_t tf) {
    if (tf == 0) {
      // TODO: revisit if this can happen... it depends on where deleted docs are checked.
      return;
    }
    docs.push_back(docid);
    tfreqs.push_back(tf);  // kept parallel to docs; only written when hasFreqs
    ttfAcc += tf;
    if (docs.size() == Postings::DOCS_BLOCK_SIZE) {
      flushDocs();
    }
  }

  void endDoc(int32_t doc) {
    addDoc(doc, curTf);
  }

  void endDoc(int32_t doc, int32_t expectedTf) {
    assert(curTf == expectedTf);
    endDoc(doc);
  }

  // Register one occurrence of the term in the current doc that carries a position.
  // The position is only stored when the field indexes positions; either way it
  // contributes to the term freq.
  void addPositionDelta(int32_t posDelta) {
    curTf++;
    if (hasPositions) {
      posdeltas[positionCount++] = posDelta;
      if (positionCount == Postings::POSITIONS_BLOCK_SIZE) {
        flushPositions();
      }
    }
  }

  void appendPositionDeltas(std::span<const int32_t> deltas) {
    assert(hasPositions);
    if (deltas.size() == 1) {
      addPositionDelta(deltas.front());
    } else {
      curTf += (int32_t)deltas.size();
      appendPositionDeltasRaw(deltas);
    }
  }

  // Copy positioned docs in source order while retaining ownership of output
  // doc-block anchors.  DeltaPull accepts a maximum count and may return
  // multiple spans before satisfying each output chunk's tf sum.
  template <typename DeltaPull>
  void addDocsWithPositions(std::span<const int32_t> docids,
                            std::span<const int32_t> tfValues,
                            DeltaPull&& deltaPull) {
    assert(hasPositions);
    copiedPositionBlocks += docids.size() == Postings::DOCS_BLOCK_SIZE;
    assert(docids.size() == tfValues.size());
    size_t offset = 0;
    while (offset < docids.size()) {
      int32_t room = Postings::DOCS_BLOCK_SIZE - (int32_t) docs.size();
      int32_t count = std::min(room, (int32_t) (docids.size() - offset));
      assert(count > 0);

      anchorPositionedDocBlock();
      int64_t expectedDeltas = 0;
      for (int32_t i = 0; i < count; i++) {
        int32_t tf = tfValues[offset + (size_t) i];
        assert(tf > 0);
        expectedDeltas += (uint32_t) tf;
      }

      int64_t appendedDeltas = 0;
      while (appendedDeltas < expectedDeltas) {
        auto deltas = deltaPull(expectedDeltas - appendedDeltas);
        assert(!deltas.empty());
        assert((int64_t) deltas.size() <= expectedDeltas - appendedDeltas);
        appendPositionDeltasRaw(deltas);
        appendedDeltas += (int64_t) deltas.size();
      }
      assert(appendedDeltas == expectedDeltas);

      auto docChunk = docids.subspan(offset, (size_t) count);
      auto tfChunk = tfValues.subspan(offset, (size_t) count);
      docs.insert(docs.end(), docChunk.begin(), docChunk.end());
      tfreqs.insert(tfreqs.end(), tfChunk.begin(), tfChunk.end());
      ttfAcc += expectedDeltas;
      assert(docs.size() == tfreqs.size());
      assert(docs.size() <= Postings::DOCS_BLOCK_SIZE);
      if (docs.size() == Postings::DOCS_BLOCK_SIZE) {
        flushDocs();
      }
      offset += (size_t) count;
    }
  }

  void setNorms(TextNormsView norms) {
    this->norms = norms;
  }

};


class DocsWriter {
  ScreamingBuilder builder;
public:

  /// This writer currently *always* writes at least 2 bytes (the number of buckets) in the screaming bitset.
  /// Decisions should be made at a higher level to not use this for 0 or all-bits-set scenarios.
  /// This writer allocates from "pool" but does not rewind.  It is safe to release after finish() is called.
  DocsWriter(MemPool& pool, OutputStream& output) : builder(pool, output) {
  }

  // TODO: choose a smaller encoding at finish() for a small doc set or a low maxDoc.
  // The limit could depend on maxDoc, so
  // we could avoid using for small indexes / segments altogether.  DocsReader could encapsulate a bitset or
  // a list of decoded docs (and we could populate that from different formats such as the lowest-bit-is-tfreq)
  // used in termdoc postings.

  // Docs should be added in order!
  void addDoc(int32_t docid) {
    builder.add(docid);
  }

  // Same as addDoc... it's named startDoc target for DocStream.pushDocs.
  void startDoc(int32_t docid) {
    builder.add(docid);
  }

  uint64_t bitmapStart() const noexcept { return builder.bitmapStart(); }

  int32_t finish() {
    builder.flush();
    return builder.cardinality();
  }
};


class PresenceWriter {
  MemPool& pool;
  PostingsWriter& postingsWriter;
  SpaceOrdinal space;
  OutputStreamPtr idOutput;
  std::optional<DocsWriter> docsWriter;
  int32_t count = 0;

  void startBitmap() {
    idOutput = postingsWriter.getOutputStream();
    docsWriter.emplace(pool, *idOutput);
    for (int32_t doc = 0; doc < count; doc++) docsWriter->addDoc(doc);
  }

public:
  PresenceWriter(MemPool& pool, PostingsWriter& postingsWriter, SpaceOrdinal space)
      : pool(pool), postingsWriter(postingsWriter), space(space) {}

  // DocStream.pushDocs calls startDoc.
  void startDoc(int32_t docid) {
    if (!docsWriter && docid != count) startBitmap();
    if (docsWriter) docsWriter->addDoc(docid);
    count++;
  }

  void startRange(int32_t first, int32_t length) {
    if (!docsWriter && first == count) count += length;
    else for (int32_t i = 0; i < length; ++i) startDoc(first + i);
  }

  int32_t numAdded() const { return count; }

  [[nodiscard]] WrittenPresence finish() {
    if (count == 0 || count == postingsWriter.getMaxDoc(space)) {
      assert(!docsWriter);
      return {count, {}};
    }
    // The gap may be at the end, after a dense prefix.
    if (!docsWriter) startBitmap();
    int32_t docsWithField = docsWriter->finish();
    auto start = docsWriter->bitmapStart();
    auto bytes = idOutput.pos() - start;
    auto slice = postingsWriter.finishStream(std::move(idOutput));
    return {docsWithField, slice.subSlice(start, bytes)};
  }

  // Writes the docs-with-field set from its docs in increasing order.
  template <class ForEachDoc>
  [[nodiscard]] static WrittenPresence write(MemPool& pool, PostingsWriter& postingsWriter,
                                             SpaceOrdinal space, int32_t docsWithField,
                                             ForEachDoc&& forEachDoc) {
    if (docsWithField == 0 || docsWithField == postingsWriter.getMaxDoc(space)) return {docsWithField, {}};
    auto guard = pool.rewindScopeGuard();
    PresenceWriter writer(pool, postingsWriter, space);
    forEachDoc([&](int32_t doc) { writer.startDoc(doc); });
    assert(writer.numAdded() == docsWithField);
    return writer.finish();
  }

};



} // end namespace
