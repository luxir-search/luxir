// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <span>
#include <string_view>

#include "AuxReader.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/store/Directory.h"

namespace luxir {

// One overlay kind readers open: a row of the kind table. Readers look a
// manifest entry's kind up here; an entry whose kind no row names is left out
// of the snapshot, so older binaries read indexes with kinds added later.
struct OverlayKind {
  std::string_view kind;
  // What the first use of a segment overlay of this kind does with invalid bytes.
  OverlayPolicy policy;
  // Opens a segment overlay's reader over its files, already open. Invalid
  // bytes throw `segment`'s SegmentCorruptError; any other failure propagates.
  std::shared_ptr<AuxReader> (*openOverlay)(std::span<const std::shared_ptr<InputFile>> files,
                                            const luxir::api::AuxIndexInfo& entry, std::string_view segment);
  // Opens a collection-level aux entry from the directory. Null when a file is
  // missing and missingFileOK is set, so the caller can reload the manifest.
  std::shared_ptr<AuxReader> (*openAux)(Directory& dir, const luxir::api::AuxIndexInfo& entry,
                                        bool missingFileOK, OpenOptions options);
};

// The built-in kinds, one row each.
std::span<const OverlayKind> builtinOverlayKinds();

// The row for `kind`, or null when readers do not know it.
const OverlayKind* findOverlayKind(std::string_view kind);

} // namespace luxir
