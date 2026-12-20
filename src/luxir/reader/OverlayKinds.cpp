// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "OverlayKinds.h"

#include <format>

#include "ReaderErrors.h"
#include "TestOverlayAuxReader.h"
#include "VectorAuxReader.h"

namespace luxir {

namespace {

// The overlay's one file; any other count is `segment`'s corruption.
std::shared_ptr<InputFile> onlyFile(std::span<const std::shared_ptr<InputFile>> files,
                                    const luxir::api::AuxIndexInfo& entry, std::string_view segment) {
  if (files.size() != 1) {
    corruptSegment(segment, std::format("overlay '{}': expected 1 file, got {}", entry.name, files.size()));
  }
  return files.front();
}

template <class Reader>
std::shared_ptr<AuxReader> openSingleFileOverlay(std::span<const std::shared_ptr<InputFile>> files,
                                                 const luxir::api::AuxIndexInfo& entry, std::string_view segment) {
  return Reader::open(onlyFile(files, entry, segment), entry, segment);
}

template <class Reader>
std::shared_ptr<AuxReader> openFromDirectory(Directory& dir, const luxir::api::AuxIndexInfo& entry,
                                             bool missingFileOK, OpenOptions options) {
  return Reader::open(dir, entry, missingFileOK, options);
}

template <class Reader>
constexpr OverlayKind singleFileKind(std::string_view kind, OverlayPolicy policy) {
  return {kind, policy, &openSingleFileOverlay<Reader>, &openFromDirectory<Reader>};
}

constexpr OverlayKind BUILTIN_KINDS[] = {
  singleFileKind<VectorAuxReader>(VectorAuxReader::KIND, OverlayPolicy::REQUIRED),
  singleFileKind<TestOverlayAuxReader>(TestOverlayAuxReader::KIND, OverlayPolicy::REQUIRED),
  singleFileKind<TestOverlayAuxReader>(TestOverlayAuxReader::ADVISORY_KIND, OverlayPolicy::ADVISORY),
};

} // namespace

std::span<const OverlayKind> builtinOverlayKinds() {
  return BUILTIN_KINDS;
}

const OverlayKind* findOverlayKind(std::string_view kind) {
  for (const auto& row : BUILTIN_KINDS) {
    if (row.kind == kind) return &row;
  }
  return nullptr;
}

} // namespace luxir
