// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <span>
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
