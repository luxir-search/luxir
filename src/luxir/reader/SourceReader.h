// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/index/StoredValues.h"
#include "luxir/source/SourceFormat.h"
#include "luxir/source/SourceMap.h"
#include "luxir/store/Directory.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/util/Once.h"

namespace luxir {

// Reads the documents a segment kept as submitted.  Opening a segment takes a
// handle on its source map and on each source file the manifest lists for it,
// sized from the manifest, and reads nothing: the map is read on the first use
// that needs it, and a file's header and footer are parsed (or, when the footer
// does not verify, the file is scanned) on the first fetch that needs that
// file, so neither opening a snapshot nor a search pays for them.  Taking the
// handles when the snapshot opens, rather than on the first fetch, is what
// keeps a reader valid after a merge retires the files, and keeps it from
// holding the directory.  A file is read by range: its header, footer and
// dictionaries once, and then only the blocks that hold the documents
// fetched, which prefetch() pins in one round over every file (on local
// storage those pins are views of the mapping and cost nothing).  A file no
// larger than its index reads, or whose footer does not verify, is read
// whole.  Thread safe once built: any number of threads may fetch, each with
// its own Cursor.
class SourceReader {
public:
  // A reader's position: the run, file and decompressed block of the last
  // fetch.  Consecutive fetches in doc order hit it without a search.
  struct Cursor {
    source::Codecs codecs;
    size_t run = 0;
    uint32_t file = UINT32_MAX;
    int64_t block = -1;
    source::DecodedBlock decoded;
    // Blocks prefetch() pinned and fetch() has not read yet, and the scope
    // holding their pins until the next prefetch, shared by the cursors one
    // prefetch() filled.
    struct Prefetched {
      uint32_t file = 0;
      int64_t block = -1;
      std::string_view bytes;
    };
    std::vector<Prefetched> prefetched;
    std::shared_ptr<OperationReadScope> pins;
  };

  // The documents of one segment a prefetch() over several reads for `cursor`.
  struct Prefetch {
    const SourceReader* reader;
    std::span<const int32_t> docs;
    Cursor* cursor;
  };

  // How many documents a caller prefetches at a time, which bounds the blocks
  // a cursor holds.
  static constexpr size_t kPrefetchDocs = 64;
  // How many documents a prefetch over several segments covers in total.
  static constexpr size_t kPrefetchRoundDocs = 4 * kPrefetchDocs;
  // Bytes of blocks after which it takes no further segment.
  static constexpr uint64_t kPrefetchRoundBytes = 8 << 20;

  enum class Status {
    OK,
    NONE,        // the doc has no stored source
    UNREADABLE,  // its map, file or block is damaged or missing
  };

  // Opens the map and the source files through `dir`, which need not outlive
  // the reader.  `files` are the segment's files as its manifest entry lists
  // them (other files are ignored): the map and the source files among them
  // are opened with their recorded sizes, and the map is read on first use.
  // Without `files` the map is read now and the files it names are opened
  // unsized.  Anything missing or damaged only makes the docs it covers
  // UNREADABLE. A bound snapshot can find out about absence on the first read.
  SourceReader(Directory& dir, std::string mapName, int32_t maxDoc,
               std::span<const FileDescriptor> files = {}, bool bound = false);

  const std::string& name() const { return mapName; }
  // The map, reading it on the first call; null if it is unreadable.  A lack of
  // memory propagates and leaves it to be read again.
  const SourceMap* sourceMap() const;

  // Whether the map loaded (its files may still be missing); reads it on the first call.
  bool mapLoaded() const { return sourceMap() != nullptr; }

  // False once the map or a file is known to be missing or unreadable, which
  // may be a transient failure, so a reopen builds a new reader.  A reader
  // whose map was not read yet is healthy while every handle opened.
  bool healthy() const { return opened && !failed.load(std::memory_order_relaxed); }

  // The record of `doc`, valid until the next fetch through `cursor`.
  Status fetch(int32_t doc, Cursor& cursor, source::Record& out) const;

  // Pins the blocks holding `docs` in one round over every file, so the
  // fetches that follow do not each wait for a block; it first reads the
  // index of each file not read yet, the same way.  Replaces what `cursor`
  // prefetched before.  A failure is left for the fetch, which reads the
  // block again.
  void prefetch(std::span<const int32_t> docs, Cursor& cursor) const;
  // The same for the documents of several segments, each with its own cursor:
  // the maps, the indexes of the files and the blocks, each step one read round
  // over all segments.  Returns how many of the first segments it covered:
  // the others' blocks would have made the round too large, or it failed.
  static size_t prefetch(std::span<const Prefetch> segments);

  // Whether a file is read by range rather than whole: it is larger than what
  // reading its index takes.
  static bool readsByRange(InputFile& input);
  // The index of a source file read by range (source::FileReader::openIndex),
  // its reads pinned in `scope`.  nullopt (with `error`) when the header or
  // footer does not verify: the file must be read whole.
  static std::optional<source::FileReader> openByRange(InputFile& input, ReadScope& scope, std::string* error);
  // The head and tail ranges (offset, length) openByRange reads first, which
  // a caller may pin in advance.
  static std::array<std::pair<uint64_t, uint64_t>, 2> indexRanges(uint64_t size);

  // JSON text of a fetched record: its bytes as submitted, or, for a document
  // received as a serialized Map, the Map rendered as JSON. False for a placeholder.
  static bool renderJson(const source::Record& record, std::string& out);

  // A fetched record parsed again, to read the values of stored fields that
  // were left out of stored fields because the record holds them (a
  // source-backed field; see StoredFieldsWriter::markSourceBacked).
  // Reusable: each parse replaces the previous record.
  class Fields {
  public:
    // False unless the record holds its document's field values
    // (source::holdsFieldValues). A malformed record fails projection.
    bool parse(const source::Record& record);

    // Calls emit(std::span<const std::string_view>) with the stored values of
    // field `name` as ingest stored them (storedValues), from its last key in
    // the document; the views last for the call.  False when the document has
    // no such key.
    template <class Emit>
    bool values(std::string_view name, Emit&& emit) const {
      const api::Val* found = nullptr;
      for (const auto& [key, val] : map.fields) {
        if (key == name) found = &*val;  // last wins, as at ingest
      }
      if (!found) return false;
      storedValues(*found, name, emit);
      return true;
    }

  private:
    std::pmr::monotonic_buffer_resource arena;
    api::Map map;
  };

private:
  struct OpenFile {
    std::shared_ptr<InputFile> input;
    std::atomic<bool>* readerFailed = nullptr;  // the reader's `failed`
    // Pins the whole file while `reader` views it; null when read by range.
    mutable std::unique_ptr<ResourceReadScope> whole;
    mutable OnceFlag parsed;
    mutable std::optional<source::FileReader> reader;
    mutable bool ranged = false;  // `reader` reads blocks by range (set before `parsed`)
    mutable std::atomic<bool> ready{false};  // get() returned once

    // The parsed file, parsing it on the first call; null if it is unreadable.
    // `seeds` is a scope where a caller pinned its indexRanges() already.
    const source::FileReader* get(const std::string& name, ReadScope* seeds = nullptr) const;
  };
  static void loadMaps(std::span<const Prefetch> segments);
  static void openFiles(std::span<const std::pair<const OpenFile*, const std::string*>> unread);

  // sourceMap() for a prefetch: any failure is left for the fetch.
  const SourceMap* mapToPrefetch() const noexcept;

  // Reads the map and matches each file it names to an open handle, opening
  // the ones not opened yet.
  void load() const;

  const std::string mapName;
  const int32_t maxDoc;
  mutable std::atomic<std::shared_ptr<InputFile>> mapInput;  // released once the map is read
  bool opened = true;                   // every handle taken at construction opened
  mutable std::atomic<bool> failed{false};  // the map or a file was found missing or unreadable
  // Source files opened at construction, by name, until load() claims them.
  mutable std::vector<std::pair<std::string, std::shared_ptr<InputFile>>> pending;
  mutable OnceFlag loaded;
  mutable std::optional<SourceMap> map;
  mutable std::vector<std::unique_ptr<OpenFile>> files;  // one per map file; OnceFlag pins them in place
};

}  // namespace luxir
