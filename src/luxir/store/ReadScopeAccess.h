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

  // One native file for a synchronous cursor. The request and open input outlive node return.
  // Headroom borrows its ticket. In recording, each slot protects at most 512 KiB until
  // replaced or reset. Drop all views and reset before any wait.
  class ItemRead {
    InputFile* file = nullptr; // Non-null after successful native selection.
    cache::PinFile* headroom = nullptr; // Fast path, protected by the enrolled request.
    bool checksParts = true; // Input wrappers may have a nontrivial typed check.
    cache::ItemRecords records;

    [[gnu::always_inline]] uint64_t checkedOffset(const ReadPart& part, uint64_t start, uint64_t bytes) const {
      assert(bytes);
      if (part.input != file) [[unlikely]] throw std::invalid_argument("item read names another file");
      uint64_t offset = part.bounds.checkedSubrangeOffset(start, bytes);
      if (checksParts) [[unlikely]] check(*file, offset, bytes, part.partKind);
      return offset;
    }
    [[gnu::always_inline]] const char* bindHeadroom(const ReadPart& part, uint64_t start, uint64_t bytes) const try {
      uint64_t offset = checkedOffset(part, start, bytes);
      return cache::residentAddress(*headroom, offset, offset + bytes);
    } catch (...) { rethrowStorageReadError(); }

    template<bool Promote>
    const char* bindRecorded(const ReadPart& part, uint64_t start, uint64_t bytes);

    struct Decline {
      const char* operator()() const noexcept { return nullptr; }
    };

    template<bool Promote, class Fallback>
    [[gnu::always_inline]] const char* tryBind(const ReadPart& part, uint64_t start, uint64_t bytes,
                                              Fallback&& fallback) {
      if (headroom) [[likely]] return bindHeadroom(part, start, bytes);
      if (file) return bindRecorded<Promote>(part, start, bytes);
      return fallback();
    }

  public:
    ItemRead() = default;
    ItemRead(ReadScopeAccess& pins, InputFile& input, uint32_t slots = 2) { open(pins, input, slots); }
    ItemRead(const ItemRead&) = delete;
    ItemRead& operator=(const ItemRead&) = delete;

    // Select a file once, outside the bind loop. Resource exhaustion leaves the loan empty.
    void open(ReadScopeAccess& pins, InputFile& input, uint32_t slots = 2);
    explicit operator bool() const noexcept { return file != nullptr; }

    // A nonempty scratch bind lasts until the next scratch bind, promotion or reset.
    // The fallback runs only for an empty ItemRead.
    template<class Fallback = Decline>
    [[gnu::always_inline]] const char* tryBindScratch(const ReadPart& part, uint64_t start, uint64_t bytes,
                                                     Fallback fallback = {}) {
      return tryBind<false>(part, start, bytes, fallback);
    }

    // For two-slot readers. A successful promotion survives scratch binds; a failure preserves
    // the previous current view. The fallback runs only for an empty ItemRead.
    template<class Fallback = Decline>
    [[gnu::always_inline]] const char* tryBindCurrent(const ReadPart& part, uint64_t start, uint64_t bytes,
                                                     Fallback fallback = {}) {
      return tryBind<true>(part, start, bytes, fallback);
    }
    void reset() noexcept { records.reset(); }
  };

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
