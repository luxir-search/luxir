// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "InputFile.h"
#include "ReadScope.h"
#include "ScopeOwner.h"
#include "StorageReadError.h"
#include "cache/PinPath.h"

namespace luxir {

// Internal cached path shared by the public facade and the segment convenience seam.
class ReadScopeAccess {
  template<bool> friend class BasicResidentRead;
  using Entry = cache::ScopeOwner;
  ReadScope& scope;
  Entry* lastOwner = nullptr; // Borrowed until the scope is destroyed.

  static Entry& create(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core);
  static Entry& ensure(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
    auto* state = scope.impl.load(std::memory_order_acquire);
    if ((uintptr_t)state > 2) return *state;
    return create(scope, core);
  }
  static ReadView fill(ReadScope& scope, Entry& owner, InputFile& file, ReadExtent extent, PartKind kind);
public:
  explicit ReadScopeAccess(ReadScope& scope) : scope(scope) {}

  Entry& owner(InputFile& file) {
    if (!lastOwner || lastOwner->core != file.imageCore) lastOwner = &owner(scope, file);
    return *lastOwner;
  }

  // Recorded ordinal points still use a temporary ledger until their loader changes.
  class Temporary {
    friend class ReadScopeAccess;
    InputFile& file;
    Entry& entry;
    cache::PinFile* headroomFile;

    Temporary(InputFile& file, Entry& entry, cache::PinFile* headroomFile)
        : file(file), entry(entry), headroomFile(headroomFile) {}

  public:
    [[gnu::always_inline]] std::optional<ReadView> tryPin(const ReadRange& range) const try {
      assert(&range.file() == &file);
      const auto& extent = range.extent();
      check(file, extent, range.kind());
      if (headroomFile) return cache::tryPinHeadroom(headroomFile->nodes, *headroomFile, extent);
      return tryChecked(entry, file, extent, range.kind());
    } catch (...) {
      rethrowStorageReadError();
    }
  };

  Temporary temporary(InputFile& file, ReadScope& temporaryScope) try {
    assert(!file.directImage);
    auto& requestOwner = owner(file);
    // An enrolled headroom owner already protects the resident bytes.
    if (requestOwner.headroom()) return Temporary(file, requestOwner, file.pinImage);
    return Temporary(file, owner(temporaryScope, file), nullptr);
  } catch (...) {
    rethrowStorageReadError();
  }

  std::optional<ReadView> tryPin(const ReadRange& range);

  // Borrows one native file for the life of the enrolled request.
  class HeadroomFile {
    friend class ReadScopeAccess;
    InputFile* file = nullptr; // The open file owns the native image.
    const cache::PinFile* image = nullptr; // Non-null only with a live headroom ticket.
    bool checksParts = true; // Wrappers can override the native file's no-op typed check.
  public:
    explicit operator bool() const noexcept { return image != nullptr; }
    [[gnu::always_inline]] const char* tryData(const ReadPart& part, uint64_t start, uint64_t bytes) const try {
      assert(image && bytes);
      if (part.input != file) [[unlikely]] throw std::invalid_argument("headroom read names another file");
      uint64_t offset = part.bounds.checkedSubrangeOffset(start, bytes);
      if (checksParts) [[unlikely]] check(*file, offset, bytes, part.partKind);
      return cache::residentAddress(*image, offset, offset + bytes);
    } catch (...) { rethrowStorageReadError(); }
  };

  HeadroomFile headroomFile(InputFile& file);

  static ReadExtent extent(InputFile& file, uint64_t offset, uint64_t bytes) {
    return ReadExtent(file.imageBytes, offset, bytes);
  }
  bool allowsResidentRead() const noexcept {
    return scope.scopeRole == ReadRole::REQUEST && scope.account && scope.account->allowsResidentRead();
  }
  static void check(InputFile& file, ReadExtent extent, PartKind kind) { file.checkRead(extent, kind); }
  static void check(InputFile& file, uint64_t offset, uint64_t bytes, PartKind kind);
  static void checkPart(InputFile& file, ReadExtent extent, PartKind kind) {
    if (extent.length()) check(file, extent, kind);
  }
  static Entry& owner(ReadScope& scope, InputFile& file) {
    return ensure(scope, file.imageCore).get(scope.scopeRole, scope.account, file.imageCore);
  }
  // The caller already checked each logical part, including each kind of an adjacent run.
  [[gnu::always_inline]] static inline std::optional<ReadView> tryChecked(
      Entry& owner, InputFile& file, ReadExtent extent, PartKind kind) {
    if (file.pinImage && owner.pin) {
      if (auto view = cache::tryPinInline(*owner.pin, *file.pinImage, extent)) return view;
    }
    return owner.tryPin(*file.imageState, extent, kind);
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
