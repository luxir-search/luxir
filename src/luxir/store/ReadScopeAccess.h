// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <expected>
#include <memory_resource>
#include <vector>

#include "InputFile.h"
#include "ReadScope.h"
#include "ScopeOwner.h"
#include "StorageReadError.h"
#include "cache/PinPath.h"

namespace luxir {

struct ScopedReadPin;

// Internal cached path shared by the public facade and the segment convenience seam.
class ReadScopeAccess {
  using Entry = cache::ScopeOwner;
  friend struct ScopedReadPin;
  ReadScope& scope;
  Entry* lastOwner = nullptr; // Borrowed until the scope is destroyed.

  static Entry& create(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core);
  static Entry& ensure(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
    auto* state = scope.impl.load(std::memory_order_acquire);
    if ((uintptr_t)state > 2) return *state;
    return create(scope, core);
  }
  static ReadView fill(ReadScope& scope, Entry& owner, InputFile& file, ReadExtent extent, PartKind kind);
  Entry* enrolledOwner(const InputFile& file) {
    if (!lastOwner || lastOwner->core != file.imageCore) {
      if (scope.lent && scope.lent->core == file.imageCore) return lastOwner = scope.lent;
      auto* state = scope.impl.load(std::memory_order_acquire);
      if ((uintptr_t)state <= 2) return nullptr;
      auto* entry = state->find(file.imageCore);
      if (!entry) return nullptr;
      lastOwner = entry;
    }
    return lastOwner;
  }
public:
  struct LocalRead;
  using ScopedPin = ScopedReadPin;

  explicit ReadScopeAccess(ReadScope& scope) : scope(scope) {}

  Entry& owner(InputFile& file) {
    if (!lastOwner || lastOwner->core != file.imageCore) lastOwner = &owner(scope, file);
    return *lastOwner;
  }

  // A speculative whole probe can use a direct view or an existing headroom ticket.
  bool canProbeWhole(const ReadPart& part) { return borrowsUnrecorded(*part.input); }
  bool borrowsUnrecorded(const InputFile& file) {
    if (file.directImage) return true;
    auto* entry = enrolledOwner(file);
    return entry && entry->headroom();
  }

  // Borrow an already protected view for the lifetime of this scope.
  std::optional<ReadView> tryHeld(const ReadRange& range);
  std::optional<ReadView> tryPin(const ReadRange& range, ScopedPin* loan = nullptr);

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

    void open(ReadScopeAccess& pins, InputFile& input, uint32_t slots, bool fittingAdjacent);

    struct Decline {
      const char* operator()() const noexcept { return nullptr; }
    };

    template<bool Promote, class Fallback>
    [[gnu::always_inline]] const char* tryBind(const ReadPart& part, uint64_t start, uint64_t bytes,
                                              Fallback&& fallback) {
      if (headroom) [[likely]] return bindHeadroom(part, start, bytes);
      if (file) {
        assert(bytes);
        if (checksParts || part.input != file || start > part.bounds.length() ||
            bytes > part.bounds.length() - start) [[unlikely]] {
          return bindRecorded<Promote>(part, start, bytes);
        }
        uint64_t offset = part.bounds.offset() + start;
        if constexpr (Promote) return records.tryBindCurrent(offset, bytes);
        return records.tryBindScratch(offset, bytes);
      }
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

    using AdjacentViews = std::array<ReadView, 2>;
    enum class AdjacentDecline { SKIPPED, CHECKED_MISS };

    // Check the physical charge, including readable slack, without admitting an owner.
    static bool fitsSlot(const ReadRange& range) noexcept;
    // Also enforce the caller's chunk limit for an adjacent union.
    static bool fitsAdjacent(const ReadRange& first, const ReadRange& second, uint32_t chunkLimit) noexcept;

    // On an unopened reader, check each kind and bind the union in one scratch slot.
    // Destroy the reader to return the loan, including after a checked miss.
    std::expected<AdjacentViews, AdjacentDecline> openAndBindAdjacent(
        ReadScopeAccess& pins, const ReadRange& first, const ReadRange& second, uint32_t chunkLimit);

    // For two-slot readers. A successful promotion survives scratch binds; a failure preserves
    // the previous current view. The fallback runs only for an empty ItemRead.
    template<class Fallback = Decline>
    [[gnu::always_inline]] const char* tryBindCurrent(const ReadPart& part, uint64_t start, uint64_t bytes,
                                                     Fallback fallback = {}) {
      return tryBind<true>(part, start, bytes, fallback);
    }
    // A fitted native miss is final. Empty loans and oversized ranges use the scoped path.
    template<bool Promote = false>
    [[gnu::always_inline]] const char* tryBindScoped(ReadScopeAccess& pins, ScopedPin& fallback,
                                                    const ReadPart& part, uint64_t start, uint64_t bytes) {
      if (auto* data = tryBind<Promote>(part, start, bytes, Decline())) return data;
      return bindScoped(pins, fallback, part, start, bytes);
    }
    // The slow continuation after a failed native bind.
    const char* bindScoped(ReadScopeAccess& pins, ScopedPin& fallback, const ReadPart& part,
                           uint64_t start, uint64_t bytes);
    // End the scratch borrow without returning the loan or clearing a current view.
    void resetScratch() noexcept { if (records) records.resetScratch(); }
    void reset() noexcept { records.reset(); }
  };

  struct ProtectedRange {
    const void* file; // Native file identity for unioning coverage.
    uint64_t first, past; // Charged byte positions including slack and a rounded tail.
    uint64_t chunks;
  };

  // Mappings have empty coverage. Opaque cache files have unknown physical geometry.
  static std::optional<ProtectedRange> protectedRange(const ReadRange& range) noexcept;

  // Estimate a batch against the ceiling without promising entitlement.
  class PinAdmission {
    struct Run { uint64_t first, past; };
    // The union of a file's ranges: ascending runs with a gap between any two.
    struct FileRuns {
      const void* file;
      std::pmr::vector<Run> runs;
    };
    std::pmr::vector<FileRuns> files; // By address.
    size_t recent = 0; // The file last looked up: a batch's ranges cluster by file.
    uint64_t remaining;
  public:
    PinAdmission(uint64_t ceiling, std::pmr::memory_resource* memory) : files(memory), remaining(ceiling) {}
    // False, with nothing changed, when the range's uncovered part does not fit.
    // Constant time when a file's ranges come in ascending order.
    bool add(const ReadRange& range);
    uint64_t remainingBytes() const noexcept { return remaining; }
  };

  // Check protected geometry without enrolling the file's cache owner.
  static bool fitsOneChunk(const ReadRange& range) noexcept;

  static ReadExtent extent(InputFile& file, uint64_t offset, uint64_t bytes) {
    return ReadExtent(file.imageBytes, offset, bytes);
  }
  bool allowsResidentRead() const noexcept {
    return scope.scopeRole == ReadRole::REQUEST && scope.account && scope.account->allowsResidentRead();
  }
  uint64_t pinCeiling() const noexcept { return scope.account ? scope.account->pinCeiling() : UINT64_MAX; }
  uint64_t pinnedBytes() const noexcept { return scope.account ? scope.account->pinnedBytes() : 0; }
  static void check(InputFile& file, ReadExtent extent, PartKind kind) { file.checkRead(extent, kind); }
  static void check(InputFile& file, uint64_t offset, uint64_t bytes, PartKind kind);
  static void checkPart(InputFile& file, ReadExtent extent, PartKind kind) {
    if (extent.length()) check(file, extent, kind);
  }
  static Entry& owner(ReadScope& scope, InputFile& file) {
    if (scope.lent && scope.lent->core == file.imageCore) return *scope.lent;
    return ensure(scope, file.imageCore).get(scope.scopeRole, scope.account, file.imageCore);
  }
  // The caller already checked each logical part, including each kind of an adjacent run.
  [[gnu::always_inline]] static inline std::optional<ReadView> tryChecked(
      Entry& owner, InputFile& file, ReadExtent extent, PartKind kind) {
    if (auto* image = file.pinImage) {
      if (owner.residentNodes) [[likely]] return cache::tryPinResident(owner.residentNodes, *image, extent);
      if (owner.pin) {
        if (auto view = cache::tryPinInline(*owner.pin, *image, extent)) return view;
      }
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

// Replaceable pins for readers whose file lacks native item loans.
struct ReadScopeAccess::LocalRead {
  ReadScope scope;
  ReadScopeAccess access;

  explicit LocalRead(ReadScopeAccess& request)
      : scope(request.scope.scopeRole, request.scope.account), access(scope) {}
};

// A cursor owns each fallback view until replacement or release.
struct ScopedReadPin {
private:
  cache::ScopeOwner* owner = nullptr; // Set only in recording mode.
  std::shared_ptr<cache::Ledger> child;
  cache::ResidentBorrow borrowed;

  std::optional<ReadView> tryRecorded(ReadScopeAccess& pins, cache::ScopeOwner& entry, InputFile& file,
                                      ReadExtent extent, PartKind kind);

public:
  ~ScopedReadPin() { reset(); }
  bool recorded() const noexcept { return owner != nullptr; }
  void reset() noexcept {
    if (!owner) return;
    borrowed.reset();
    if (child) {
      owner->core->release(*child);
      child.reset();
    }
    owner = nullptr;
  }
  std::optional<ReadView> tryPin(ReadScopeAccess& pins, const ReadRange& range) {
    return pins.tryPin(range, this);
  }
  // Each typed part of the extent has already been checked. The loan is empty on entry.
  std::optional<ReadView> tryChecked(ReadScopeAccess& pins, InputFile& file, ReadExtent extent, PartKind kind) {
    assert(!owner);
    auto& entry = pins.owner(file);
    if (entry.headroom()) return ReadScopeAccess::tryChecked(entry, file, extent, kind);
    return tryRecorded(pins, entry, file, extent, kind);
  }
};

} // namespace luxir
