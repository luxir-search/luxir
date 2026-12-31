// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/reader/StoredChunkCodec.h"
#include "luxir/schema/SourceSettings.h"
#include "luxir/source/SourceMap.h"
#include "luxir/store/Directory.h"

namespace luxir {

// Root placement from the pinned initial generation. A negative destination drops the row.
using SourceDocMap = std::function<int32_t(size_t source, int32_t local)>;

// Moves records between files on behalf of the layout below, which knows
// files, ordinals and counts but nothing about a record.  One instance serves
// one merge and writes at most one output file.
class SourceRelocation {
public:
  virtual ~SourceRelocation() = default;

  // Whether ordinals [from, from + count) of `file` can be read.  Asked for
  // every range of a file before any of it is copied; one false answer keeps
  // the file referenced as it is.
  virtual bool verify(const SourceFileRef& file, uint32_t from, uint32_t count) = 0;

  // Appends those records to the output file, opening it on first use.
  // `firstOut` receives the output ordinal of the first one.  Throws if a
  // verified range cannot be read after all.
  virtual void copy(const SourceFileRef& file, uint32_t from, uint32_t count, uint32_t& firstOut) = 0;

  // The output file's name, once copy() has opened it.
  virtual const std::string& outputName() const = 0;

  // Finishes the output file, if one was opened: its reference and descriptor.
  struct Output {
    SourceFileRef ref;
    FileDescriptor descriptor;
  };
  virtual std::optional<Output> finish() = 0;
};

struct SourceMergeResult {
  SourceMap map;                           // the merged segment's map; empty if no doc has a source
  std::optional<FileDescriptor> written;   // the file holding relocated records, if any
  std::vector<std::string> unreadable;     // files kept by reference because they could not be verified
};

int64_t sourceMapWorkspace(size_t maxPieces, std::span<const SourceMap* const> inputs);

// Builds the merged segment's source map.  A merge moves pointers, not bytes:
// a file that still has at least settings.minLiveRatio of its records live, is
// at least settings.minFileBytes, and holds at least 1/settings.maxFiles of the
// output's live bytes is referenced as it is.  Any other file referenced by the
// inputs has its live records copied into one new file through `relocation`,
// so garbage and small files do not accumulate; a segment therefore references
// at most maxFiles + 1 files.  A file the relocation cannot verify stays
// referenced instead, so an unreadable file never costs more than it already
// has.  Documents land where docMap puts them.
SourceMergeResult mergeSources(const SourceSettings& settings, std::span<const SourceMap* const> inputs,
                               SourceDocMap docMap, SourceRelocation& relocation, size_t maxPieces = 0);

// The origin a file written by a merge records in its header.
inline constexpr std::string_view SOURCE_MERGE_ORIGIN = "merge";

// The relocation for the source file format: verifies block checksums, copies
// a full block as it is and repacks the records of a partial one (a flush's
// last block) so small blocks fold together.  newName() names the output file
// when it is first needed.
// With `dictionary` (prepared for settings.mergeDictionaryFormat()) the output
// file carries it and compresses with it: a full block is copied as it is only
// when it was compressed with the same codec and dictionary, by a merge or at
// the level merges use, and is recompressed otherwise.
std::unique_ptr<SourceRelocation> sourceFormatRelocation(
    Directory& dir, const SourceSettings& settings, std::function<std::string()> newName,
    std::shared_ptr<const StoredCompressionDictionary> dictionary = {});

// The least source a dictionary is trained from. Files carry their dictionary,
// so it has to stay small next to them: a hundredth of its sample, about 5 KiB
// here and settings.dictionaryBytes once the store fills the sample budget
// (StoredChunkCompressor::dictionarySampleBudget).
inline constexpr size_t MIN_SOURCE_DICTIONARY_SAMPLE = 512 * 1024;

struct SourceDictionary {
  std::string bytes;    // empty if training failed
  uint64_t sample = 0;  // bytes it was trained from; 0 if there was no training
};

// Trains a source dictionary of at most settings.dictionaryBytes from bodies
// sampled across the files the inputs reference, spread over their blocks.
// `previousSample` is what the store's dictionary was trained from (0: none).
// There is no training unless the files hold twice that, so a store trains
// again only a few times, until a sample fills the budget.
SourceDictionary trainSourceDictionary(Directory& dir, const SourceSettings& settings,
                                       std::span<const SourceMap* const> inputs, uint64_t previousSample = 0);

}  // namespace luxir
