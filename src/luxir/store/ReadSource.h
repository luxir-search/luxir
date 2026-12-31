// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>

namespace luxir {

struct ReadIdentity {
  std::string backend;
  std::string nameSpace;
  std::string incarnation;
  std::string version;  // Identifies an immutable file, not its pathname.
  bool operator==(const ReadIdentity&) const = default;
};

struct ReadIdentityHash {
  size_t operator()(const ReadIdentity& identity) const noexcept;
};

// A source gave an op up because its context expired: nobody waits for the bytes any more. The
// cache fails the fill like any other error, and a round whose own context has not expired reads
// the range again instead of failing with another reader's deadline.
class ReadAbandonedError : public std::runtime_error {
public:
  const bool cancelled;  // The stop token, not the deadline, ended the wait.
  explicit ReadAbandonedError(bool cancelled);
};

// What the owner of a read scope tells the sources that fill it. Immutable but for its counters.
// A fill carries the context of the read that started it, or of the first required read that
// joined it while it was advice with no op issued yet, and retains it until its last op completes.
// Other reads that join share the fill but not its context.
struct ReadContext {
  using Clock = std::chrono::steady_clock;
  // Past the deadline, or once stop is requested, nobody waits for the bytes on this context's
  // behalf: a source should not start, or keep waiting to start, work for the op (connections,
  // admission, retries). A transfer already under way may still be worth finishing, since a
  // later reader can use the bytes. The cache itself enforces neither.
  Clock::time_point deadline = Clock::time_point::max();
  std::stop_token stop;
  // What sources spent for the owner, counted by the sources: requests sent and bytes moved,
  // which merging, retries or compression make differ from the op lengths.
  mutable std::atomic<uint64_t> requests = 0;
  mutable std::atomic<uint64_t> bytes = 0;
  bool expired() const noexcept { return stop.stop_requested() || Clock::now() >= deadline; }
  // Throws ReadAbandonedError once expired; a source calls it before it starts an op's work.
  void check() const;
};
using ReadContextPtr = std::shared_ptr<const ReadContext>;

// Why the bytes are read: scheduling hints only, never a change to what the op must deliver. A
// source may order or throttle work by them, but completes every op it accepts.
struct ReadOp {
  uint64_t offset;
  uint64_t length;
  char* dest;
  // No required read waited on these bytes when the op was issued: advice or readahead. A
  // required read can join an advisory op already in flight, so it is not safe to drop or stall.
  bool advisory = false;
  // The bytes include metadata, which readers navigate by before they read data; see isMetadata.
  bool metadata = false;
  // Its fill's context (see ReadContext), valid until the source reports the op done; null for none.
  const ReadContext* context = nullptr;
};

// Nonempty, nonthrowing callback; exactly once per supplied op, possibly inline and concurrent.
using ReadDone = std::function<void(size_t op, std::exception_ptr)>;

class ReadSource {
public:
  struct Shape {
    uint64_t preferredBytes;  // Zero means no preference.
    uint64_t maxBytes;  // Zero means no limit.
    uint32_t concurrency;  // At least one per file. The source bounds active work across files.
    // Upper bound on additional retained bytes per cache op. Zero if inline or budgeted by the source.
    uint32_t queuedBytes = 0;
    // The widest run of unasked bytes the source would rather read through than pay a second request
    // for: roughly its per-request latency times its throughput. Zero never reads through for it.
    uint64_t gapBytes = 0;
  };
  virtual ~ReadSource() = default;
  virtual uint64_t size() const = 0;
  virtual const ReadIdentity& identity() const = 0;
  // Caller budgets pending work and retains destinations and source through completion.
  // Copy needed descriptors and never wait for a worker slot. Do not report ordinary queue depth as EAGAIN.
  // Before invoking done on any outcome, stop accessing the destination, free the storage counted in
  // queuedBytes and release locks needed for resubmission. The cache may reuse the reservation, reissue
  // the range or destroy the fetch inside done.
  // A completion must not wait for another read.
  // A source that needs time between attempts is responsible for that delay.
  virtual void read(std::span<const ReadOp> ops, ReadDone done) noexcept = 0;
  virtual Shape shape() const = 0;
  // A required read now waits on an op issued as advisory and not yet reported done. op names it by
  // dest and carries its new class. A source that may still hold the op queued behind other advice
  // can serve it as required from here on. A hint: it may be ignored or name an op already started.
  // Called under the caller's locks: do not block or call back.
  virtual void promote(const ReadOp& op) noexcept { (void)op; }
};

// A proved loss of an already opened immutable file; opening a missing name is not expiry.
class ReadExpiredError : public std::system_error {
  ReadIdentity fileIdentity;
public:
  ReadExpiredError(ReadIdentity identity, int error);
  const ReadIdentity& identity() const noexcept { return fileIdentity; }
};

void checkReadOp(ReadOp op, uint64_t fileSize);
// Maps post-open errno, preserving the identity and original code for terminal expiry.
std::exception_ptr readSourceError(const ReadIdentity& identity, int error) noexcept;

} // namespace luxir
