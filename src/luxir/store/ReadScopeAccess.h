// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "InputFile.h"
#include "ReadScopeState.h"
#include "StorageReadError.h"
#include "cache/PinPath.h"

namespace luxir {

// Internal cached path shared by the public facade and the segment convenience seam.
class ReadScopeAccess {
  using Entry = ReadScope::Impl::Entry;
  static ReadView fill(ReadScope& scope, Entry& owner, InputFile& file, ReadExtent extent, PartKind kind);
public:
  static ReadExtent extent(InputFile& file, uint64_t offset, uint64_t bytes) {
    return ReadExtent(file.imageBytes, offset, bytes);
  }
  static void check(InputFile& file, ReadExtent extent, PartKind kind) { file.checkRead(extent, kind); }
  static Entry& owner(ReadScope& scope, InputFile& file) {
    return ReadScope::Impl::ensure(scope, file.imageCore).get(scope, file.imageCore);
  }
  // The caller already checked each logical part, including each kind of an adjacent run.
  [[gnu::always_inline]] static inline std::optional<ReadView> tryChecked(
      Entry& owner, InputFile& file, ReadExtent extent, PartKind kind) {
    if (file.pinImage && owner.pin) {
      if (auto view = cache::tryPinInline(*owner.pin, *file.pinImage, extent)) return view;
    }
    return owner.core->tryPin(*owner.ledger, *file.imageState, extent, kind);
  }
  static std::optional<ReadView> tryPin(ReadScope& scope, InputFile& file, ReadExtent extent, PartKind kind) {
    if (!extent.length()) return ReadView();
    check(file, extent, kind);
    return tryChecked(owner(scope, file), file, extent, kind);
  }
  [[gnu::always_inline]] static inline ReadView pin(
      ReadScope& scope, InputFile& file, ReadExtent extent, PartKind kind) {
    if (!extent.length()) return {};
    check(file, extent, kind);
    auto& entry = owner(scope, file);
    if (auto view = tryChecked(entry, file, extent, kind)) return *view;
    return fill(scope, entry, file, extent, kind);
  }
};

} // namespace luxir
