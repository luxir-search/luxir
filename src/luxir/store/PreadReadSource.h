// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <filesystem>
#include <memory>
#include "ReadIOPool.h"
#include "ReadSource.h"

namespace luxir {

class FSReadHandle;

struct PreadOptions {
  bool direct = false;
  uint32_t transientRetries = 2;  // Shared by all partial reads of one op; EINTR does not spend it.
  std::chrono::milliseconds retryDelay = std::chrono::milliseconds(1);
};

class PreadReadSource final : public ReadSource {
  std::shared_ptr<FSReadHandle> file;
  std::shared_ptr<ReadIOPool> pool;
  PreadOptions options;
public:
  // identity.version must be empty; the retained open descriptor supplies the immutable version.
  PreadReadSource(const std::filesystem::path& path, std::shared_ptr<ReadIOPool> pool,
                  ReadIdentity identity, PreadOptions options = {});
  // Shares the already opened file, including its captured identity and direct-I/O state.
  // The held handle fixes direct I/O; only retry options apply to this overload.
  PreadReadSource(std::shared_ptr<FSReadHandle> file, std::shared_ptr<ReadIOPool> pool, PreadOptions options = {});
  ~PreadReadSource() override;
  uint64_t size() const override;
  const ReadIdentity& identity() const override;
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
  Shape shape() const override;
  void promote(const ReadOp& op) noexcept override;
};

} // namespace luxir
