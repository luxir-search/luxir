// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadSource.h"

#include <cerrno>
#include <limits>
#include <stdexcept>
#include <utility>

namespace luxir {

size_t ReadIdentityHash::operator()(const ReadIdentity& identity) const noexcept {
  size_t result = 0;
  for (const auto* field : {&identity.backend, &identity.nameSpace, &identity.incarnation, &identity.version}) {
    result ^= std::hash<std::string>()(*field) + (size_t)0x9e3779b9 + (result << 6) + (result >> 2);
  }
  return result;
}

ReadAbandonedError::ReadAbandonedError(bool cancelled)
    : std::runtime_error(cancelled ? "read abandoned: request cancelled" : "read abandoned: request deadline passed"),
      cancelled(cancelled) {}

void ReadContext::check() const {
  if (stop.stop_requested()) throw ReadAbandonedError(true);
  if (Clock::now() >= deadline) throw ReadAbandonedError(false);
}

ReadExpiredError::ReadExpiredError(ReadIdentity identity, int error)
    : std::system_error(error, std::generic_category(), "opened read source expired"), fileIdentity(std::move(identity)) {}

void checkReadOp(ReadOp op, uint64_t fileSize) {
  if (op.offset > fileSize || op.length > fileSize - op.offset || op.length > std::numeric_limits<size_t>::max()) {
    throw std::out_of_range("read source range exceeds file or addressable length");
  }
  if (op.length && !op.dest) throw std::invalid_argument("read source needs a destination");
}

std::exception_ptr readSourceError(const ReadIdentity& identity, int error) noexcept {
  try {
    if (error == ESTALE || error == ENOENT) throw ReadExpiredError(identity, error);
    throw std::system_error(error, std::generic_category(), "read source");
  } catch (...) {
    return std::current_exception();
  }
}

} // namespace luxir
