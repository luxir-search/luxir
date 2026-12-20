// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "AuxReader.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/store/Directory.h"

namespace luxir {

class ReadRound;
struct SegmentOverlayKindInfo;

// One overlay kind readers open: a row of the kind table. Readers look a
// manifest entry's kind up here; an entry whose kind no row names is left out
// of the snapshot, so older binaries read indexes with kinds added later.
// Built-in kinds are fixed rows; a plugin's kinds are rows appended when it
// registers them (SegmentOverlayRegistry), before any snapshot opens. A row
// never moves, so a segment overlay keeps a pointer to its row.
struct OverlayKind {
  std::string_view kind;
  // What the first use of a segment overlay of this kind does with invalid bytes.
  OverlayPolicy policy;
  // Opens a segment overlay's reader over its files, already open. Invalid
  // bytes throw `segment`'s SegmentCorruptError; any other failure propagates.
  // Reads may go through `round`, a round over a staging scope that lives for
  // the call.
  std::shared_ptr<AuxReader> (*openOverlay)(const OverlayKind& row, std::span<const std::shared_ptr<InputFile>> files,
                                            const luxir::api::AuxIndexInfo& entry, std::string_view segment,
                                            ReadRound& round);
  // Opens a collection-level aux entry from the directory. Null when a file is
  // missing and missingFileOK is set, so the caller can reload the manifest.
  // A kind without collection-level entries leaves it null.
  std::shared_ptr<AuxReader> (*openAux)(Directory& dir, const luxir::api::AuxIndexInfo& entry,
                                        bool missingFileOK, OpenOptions options);
  // A plugin kind's registration (its maker, open and version); null for built-ins.
  const SegmentOverlayKindInfo* plugin = nullptr;
  // The text before the first '.' of every AuxIndexInfo.name of this kind
  // ("vec" for "vec.title_v"). A plugin kind's is the kind itself. No two
  // kinds of different owners may share one, or their names could collide.
  std::string_view nameSpace = kind;
};

// The built-in kinds, one row each.
std::span<const OverlayKind> builtinOverlayKinds();

// The row for `kind`: a built-in row, else a registered one; null when readers
// do not know it.
const OverlayKind* findOverlayKind(std::string_view kind);

// Whether `name` is taken as a kind or as the name space of a row's overlays.
// A new kind must not be: its overlay names could equal those of another kind.
bool overlayKindNameTaken(std::string_view name);

// Appends a row for a plugin kind. The row's `kind` must outlive the process
// (the registry owns it). Throws std::invalid_argument when overlayKindNameTaken
// holds for its kind or name space. Startup only: SegmentOverlayRegistry::add
// calls it before the registry freezes.
const OverlayKind& addOverlayKind(const OverlayKind& row);

} // namespace luxir
