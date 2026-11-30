// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include "ReadSource.h"

namespace luxir {

class RAMReadSource final : public ReadSource {
  std::shared_ptr<const char[]> data;  // Aliases the immutable allocation and its existing charge.
  uint64_t bytes;
  ReadIdentity fileIdentity;
public:
  RAMReadSource(std::shared_ptr<const char[]> data, uint64_t size, ReadIdentity identity);
  uint64_t size() const override { return bytes; }
  const ReadIdentity& identity() const override { return fileIdentity; }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
  Shape shape() const override { return {0, 0, 1}; }
};

} // namespace luxir
