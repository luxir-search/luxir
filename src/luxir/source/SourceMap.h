// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "luxir/store/Directory.h"

namespace luxir {

// Where a segment's documents keep their source: runs of doc IDs that map onto
// consecutive ordinals of one source file.  A flushed segment has one run over
// one file.  A merge keeps doc order and drops deleted docs, so its map is the
// inputs' runs, cut at the dropped docs, over the files the inputs referenced
// (plus a file the merge wrote for the ones it relocated).  Doc IDs without a
// run have no source.
//
// Stored as "s<seg>.<epoch>__S<gen>", a Luxir-internal file (not the frozen format of
// the source files it names): a varint image of the files, the runs and the
// version table, laid out in SourceMap.cpp.
struct SourceRun {
  int32_t docStart = 0;
  int32_t count = 0;
  uint32_t file = 0;     // index into SourceMap::files
  uint32_t ordinal = 0;  // ordinal in that file of the run's first doc
};

// A source file a map refers to, with what a merge needs to decide whether to
// keep referencing it without opening it.
struct SourceFileRef {
  std::string name;    // "v<seq>.<epoch>"
  uint32_t docs = 0;   // records in the whole file, live or not
  uint64_t bytes = 0;  // file size
};

// A doc pointed at a new record by a patch (SourceMap::replace).
struct SourceReplacement {
  int32_t doc = 0;
  uint32_t file = 0;
  uint32_t ordinal = 0;
  uint64_t version = 0;  // 0 keeps the doc's recorded version, if any
};

class SourceMap {
public:
  std::vector<SourceFileRef> files;  // in first-use order
  std::vector<SourceRun> runs;       // ascending docStart, non-overlapping
  // Docs whose record a patch replaced without reindexing them, with the
  // patch's update version, which is their _version_ (their birth in the
  // segment is the version they were indexed with). Ascending doc.
  std::vector<std::pair<int32_t, uint64_t>> versions;

  // Index of the file named `ref.name` in files, adding it when new.
  uint32_t fileIndex(const SourceFileRef& ref);

  // Appends a run.  Extends the previous run when it continues in the same file.
  void addRun(int32_t docStart, int32_t count, uint32_t file, uint32_t ordinal);

  // The file and ordinal holding doc's source; false if it has none.
  bool locate(int32_t doc, uint32_t& file, uint32_t& ordinal) const;

  // As locate, with `hint` the index of the run a previous call found: it and
  // the run after it are tried before the binary search, so lookups in doc
  // order cost no search. Set to the run found.
  bool locate(int32_t doc, size_t& hint, uint32_t& file, uint32_t& ordinal) const;

  // Points `doc` at `ordinal` of `file` and records `version` as its version,
  // splitting the run that covered it.
  void replace(int32_t doc, uint32_t file, uint32_t ordinal, uint64_t version);
  // As above for many docs in one pass over the runs; `sorted` is in
  // ascending doc order without repeats.
  void replace(std::span<const SourceReplacement> sorted);

  // Drops the files no run refers to.
  void dropUnreferencedFiles();

  // The version a patch recorded for doc, or 0.
  uint64_t version(int32_t doc) const;

  // Orders the runs by docStart and joins adjacent ones, for runs added out of
  // order (a merge that reorders documents).
  void normalize();

  // Docs covered by a run.
  int64_t coveredDocs() const;

  // Writes the map as `name`, appending the name to `names` and its descriptor to `descriptors`.
  void write(Directory& dir, const std::string& name, std::vector<std::string>* names,
             std::vector<FileDescriptor>* descriptors) const;

  // Reads and verifies `name`; throws std::runtime_error when it is damaged or inconsistent.
  static SourceMap read(Directory& dir, const std::string& name, int32_t maxDoc);
  // From an open file. Charge the decoded directory before allocating it.
  static SourceMap read(InputFile& file, const std::string& name, int32_t maxDoc,
                        std::function_ref<void(size_t)> charge = [](size_t) {});
};

}  // namespace luxir
