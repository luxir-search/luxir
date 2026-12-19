// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"

namespace luxir {

class ObjectReadSource final : public ReadSource {
  std::shared_ptr<ObjectStore> store;
  ReadIdentity fileIdentity;  // incarnation holds the full key, version the optional validator.
  uint64_t bytes;
  std::shared_ptr<void> lease; // A direct writer can retire the key after this source closes.
public:
  ObjectReadSource(std::shared_ptr<ObjectStore> store, ReadIdentity identity, uint64_t size, std::shared_ptr<void> lease = {});
  uint64_t size() const override { return bytes; }
  const ReadIdentity& identity() const override { return fileIdentity; }
  Shape shape() const override;
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
  void promote(const ReadOp& op) noexcept override { store->promoteRange(op); }
};

} // namespace luxir
