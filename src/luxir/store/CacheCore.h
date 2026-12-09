// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include "ReadAccounts.h"
#include "ReadSource.h"
#include "ReadTypes.h"

namespace luxir::cache {
class ScopeOwner;

// Opaque stable owners; implementations retain sources, accounts and engine state as needed.
class FileState {
protected:
  FileState() = default;
public:
  virtual ~FileState() = default;
  FileState(const FileState&) = delete;
  FileState& operator=(const FileState&) = delete;
};

class Ledger {
protected:
  Ledger() = default;
public:
  virtual ~Ledger() = default;
  Ledger(const Ledger&) = delete;
  Ledger& operator=(const Ledger&) = delete;
};

struct CacheRead {
  std::shared_ptr<FileState> file;
  ReadExtent extent;
  PartKind kind;
};

// Exactly once for every required slot, even on partial scheduling failure; never throws.
// Publishes storage results only. May reenter tryPin/submit, but must not wait for source I/O,
// including a cold pin, round wait or draining destruction; hand that work back to the owner.
using CacheDone = std::function<void(size_t slot, ReadView view, std::exception_ptr error)>;

// Both the independent test engine and the production core implement this protocol-neutral seam.
class CacheCore {
public:
  virtual ~CacheCore() = default;
  // Construct the selected root ownership once. The caller owns it through joined destruction.
  // The default uses a recorded ledger; cores with another protection mode may specialize it.
  // Transparent decorators forward admission with self retaining the outermost decorator.
  virtual ScopeOwner* admit(const std::shared_ptr<CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account);
  // Validate identity and size against source; reject conflicting repeated opens.
  virtual std::shared_ptr<FileState> open(const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) = 0;
  // A child shares its parent's entitlement and may rely on coverage the parent already holds. Same
  // role, account and engine; the parent stays active until the child's adoption or release.
  virtual std::shared_ptr<Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
      std::shared_ptr<Ledger> parent = {}) = 0;
  // Check extent.fileSize against file and protect slack. Recorded owners charge their union;
  // an enrolled headroom request instead prevents eviction until its protection lifetime ends.
  virtual std::optional<ReadView> tryPin(Ledger& ledger, FileState& file, ReadExtent extent, PartKind kind) = 0;
  // Borrow spans only for this call; advisory work must retain no ledger or callback references.
  // A fill this call starts carries `context` (which may be null) to its source ops; see ReadContext.
  virtual void submit(Ledger& round, std::span<const CacheRead> required,
      std::span<const CacheRead> advisory, CacheDone done, const ReadContextPtr& context) noexcept = 0;
  // Transfer stable nodes without allocation or accounting changes; same role/account/engine only.
  // A child with a declared parent can only be adopted by that parent, after its own children finish.
  virtual void adopt(Ledger& parent, Ledger& round) noexcept = 0;
  // Once, after users and required work join, for an unadopted ledger or an owning parent.
  virtual void release(Ledger& ledger) noexcept = 0;
};

} // namespace luxir::cache
