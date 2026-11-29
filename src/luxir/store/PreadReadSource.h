// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <filesystem>
#include <memory>
#include "ReadIOPool.h"
#include "ReadSource.h"

namespace luxir {

struct PreadOptions {
  bool direct = false;
  uint32_t transientRetries = 2;  // Shared by all partial reads of one op; EINTR does not spend it.
  std::chrono::milliseconds retryDelay = std::chrono::milliseconds(1);
};

class PreadReadSource final : public ReadSource {
  struct File;
  std::shared_ptr<File> file;
  std::shared_ptr<ReadIOPool> pool;
public:
  // identity.version must be empty; the retained open descriptor supplies the immutable version.
  PreadReadSource(const std::filesystem::path& path, std::shared_ptr<ReadIOPool> pool,
                  ReadIdentity identity, PreadOptions options = {});
  ~PreadReadSource() override;
  uint64_t size() const override;
  const ReadIdentity& identity() const override;
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
  Shape shape() const override;
};

} // namespace luxir
