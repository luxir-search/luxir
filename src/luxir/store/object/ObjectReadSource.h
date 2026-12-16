// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"

namespace luxir {

class ObjectReadSource final : public ReadSource {
  std::shared_ptr<ObjectStore> store;
  ReadIdentity fileIdentity;  // incarnation holds the full key, version the optional validator.
  uint64_t bytes;
public:
  ObjectReadSource(std::shared_ptr<ObjectStore> store, ReadIdentity identity, uint64_t size);
  uint64_t size() const override { return bytes; }
  const ReadIdentity& identity() const override { return fileIdentity; }
  Shape shape() const override;
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
};

} // namespace luxir
