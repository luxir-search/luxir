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

struct ReadOp {
  uint64_t offset;
  uint64_t length;
  char* dest;
};

// Nonempty, nonthrowing callback; exactly once per supplied op, possibly inline and concurrent.
using ReadDone = std::function<void(size_t op, std::exception_ptr)>;

class ReadSource {
public:
  struct Shape {
    uint64_t preferredBytes;  // Zero means no preference.
    uint64_t maxBytes;  // Zero means no limit.
    uint32_t concurrency;  // At least one; the source also bounds work across files.
    // The widest run of unasked bytes the source would rather read through than pay a second request
    // for: roughly its per-request latency times its throughput. Zero never reads through for it.
    uint64_t gapBytes = 0;
  };
  virtual ~ReadSource() = default;
  virtual uint64_t size() const = 0;
  virtual const ReadIdentity& identity() const = 0;
  // Copies the descriptors it needs; caller retains destinations and source through completion.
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
