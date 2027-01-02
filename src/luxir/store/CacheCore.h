// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <exception>
#include <memory>
#include <optional>
#include <span>
#include "ReadAccounts.h"
#include "ReadSource.h"
#include "ReadTypes.h"
#include "RequestControl.h"

namespace luxir { struct ReadOwnerStorage; }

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
  // The reader takes the data once, in order, and does not expect it back. The cache may evict it before
  // other data once finishedReading() names it. Shared with an ordinary read, it is kept like any other.
  bool onePass = false;
};

struct CacheResult {
  ReadView view;
  std::exception_ptr error;
};

// Only the submitting owner uses the handle. Drop pending protection before releasing the ledger.
// The handle may be destroyed after release while the ledger object is still alive.
class CacheSubmission {
public:
  // Called in declaration order with the matching result slot from submit.
  virtual void finish(size_t slot, CacheResult& result, RequestControl* caller = nullptr) = 0;
  virtual void dropPending() noexcept = 0;  // Remove pending protection before releasing the ledger.
  virtual void discard() noexcept = 0;  // Drops pending protection and destroys the submission.
protected:
  ~CacheSubmission() = default;
};

struct DiscardSubmission {
  void operator()(CacheSubmission* submission) const noexcept { submission->discard(); }
};

using SubmissionHandle = std::unique_ptr<CacheSubmission, DiscardSubmission>;

struct SubmitResult {
  SubmissionHandle pending;
  std::exception_ptr error;  // Common setup failure.
  // A planning interruption must match the caller's latched cause, including for advice.
  RequestControl::StopReason interruption = RequestControl::StopReason::NONE;
};

// Both the independent test engine and the production core implement this protocol-neutral seam.
class CacheCore {
public:
  virtual ~CacheCore() = default;
  // Capacity available to shared read planners. An opaque cache can decline speculation.
  virtual uint64_t dataCapacity() const noexcept { return 0; }
  // Granularity shared by the cached data and the protected read ranges.
  virtual uint64_t chunkBytes(FileState&) const noexcept { return 0; }
  // The widest run of unasked bytes one fetch of the file reads through rather than issue a second
  // request: the source's declared gap, or the store's override, within the file's fetch size. A
  // planner may ask that much more to save a wave. Zero for none.
  virtual uint64_t readThroughBytes(FileState&) const noexcept { return 0; }
  // Construct the selected root ownership once. The caller owns it through joined destruction.
  // The default uses a recorded ledger; cores with another protection mode may specialize it.
  // Transparent decorators forward admission with self retaining the outermost decorator.
  virtual ScopeOwner* admit(const std::shared_ptr<CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account);
  // As admit, but an engine may construct the owner in `storage`; the scope then destroys it in place.
  virtual ScopeOwner* admitInto(const std::shared_ptr<CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account, ReadOwnerStorage&) {
    return admit(self, role, account);
  }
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
  // Fill immediate results and return the owner handle for unresolved slots, if any.
  // Provide one fresh, value-initialized result slot per required declaration, in declaration order.
  // Borrow spans and caller only for this call. Advice retains neither a ledger nor a submission.
  // A fill this call starts carries `context` (which may be null) to its source ops; see ReadContext.
  virtual SubmitResult submit(Ledger& round, std::span<const CacheRead> required,
      std::span<const CacheRead> advisory, std::span<CacheResult> results, RequestControl* caller = nullptr, const ReadContextPtr& context = {}) noexcept = 0;
  // Transfer stable nodes without allocation or accounting changes; same role/account/engine only.
  // A child with a declared parent can only be adopted by that parent, after its own children finish.
  virtual void adopt(Ledger& parent, Ledger& round) noexcept = 0;
  // Once, after users and submissions finish or discard, for an unadopted ledger or an owning parent.
  virtual void release(Ledger& ledger) noexcept = 0;
  // A CacheRead::onePass reader is done with these bytes. A hint, after which reading them again is still
  // correct: the cache may take them before anything else when it needs room, and keeps them otherwise.
  virtual void finishedReading(FileState& file, ReadExtent extent) noexcept {}
};

} // namespace luxir::cache
