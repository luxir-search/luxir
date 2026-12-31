// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "luxir/reader/SegmentCore.h"
#include "luxir/store/ReadRound.h"

namespace luxir {

// Binds parts, or slices of parts, of several segments on cached images in one
// shared round, before their readers pin them one at a time. A resident part is pinned in
// place; the others are required together and adopted into the scope, so each
// reader's own pin then finds its bytes held. Best effort: a part that cannot
// be pinned or read here is left to the reader's demand path, which reports
// the error. Direct images and empty parts are skipped.
class SharedPartRound {
  ReadScope& scope;
  std::optional<ReadRound> round; // Built at the first miss; a resident set constructs none.
  size_t required = 0;
  bool stopped = false; // A pin limit or a round that cannot grow: leave the rest to demand.

public:
  explicit SharedPartRound(ReadScope& scope) : scope(scope) {}
  SharedPartRound(const SharedPartRound&) = delete;
  SharedPartRound& operator=(const SharedPartRound&) = delete;

  void add(SegmentCore& core, field_parts::Slice slice, PartKind kind) noexcept;
  // Whether any part added so far was not resident.
  bool misses() const { return required != 0; }
  // Submits the misses, waits for them and adopts what arrived. Returns the parts required.
  size_t finish();
};

} // namespace luxir
