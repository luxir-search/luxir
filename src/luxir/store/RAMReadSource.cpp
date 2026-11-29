// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "RAMReadSource.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace luxir {

RAMReadSource::RAMReadSource(std::shared_ptr<const char[]> data, uint64_t size, ReadIdentity identity)
    : data(std::move(data)), bytes(size), fileIdentity(std::move(identity)) {
  if (bytes > std::numeric_limits<size_t>::max() || (bytes && !this->data)) {
    throw std::invalid_argument("invalid immutable RAM allocation");
  }
}

void RAMReadSource::read(std::span<const ReadOp> ops, ReadDone done) noexcept {
  for (size_t i = 0; i < ops.size(); ++i) {
    std::exception_ptr error;
    try {
      checkReadOp(ops[i], bytes);
      if (ops[i].length) std::memcpy(ops[i].dest, data.get() + ops[i].offset, (size_t)ops[i].length);
    } catch (...) { error = std::current_exception(); }
    done(i, error);
  }
}

} // namespace luxir
