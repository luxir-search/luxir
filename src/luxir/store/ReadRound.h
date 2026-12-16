// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <exception>
#include <memory>
#include "ReadScope.h"

namespace luxir {

// One owner builds, submits, settles, then adopts or discards. The cache owns concurrent fills.
class ReadRound {
  struct Impl;
  std::unique_ptr<Impl> impl;
public:
  explicit ReadRound(ReadScope& scope);
  ~ReadRound() noexcept;  // Discards unadopted pins. Call wait() to drain required work.
  ReadRound(const ReadRound&) = delete;
  ReadRound& operator=(const ReadRound&) = delete;
  ReadRound(ReadRound&&) = delete;
  ReadRound& operator=(ReadRound&&) = delete;
  size_t require(ReadRange range);
  void advise(ReadRange range);
  void submit() noexcept;
  void wait();
  void discard() noexcept;
  bool ok(size_t slot) const;
  ReadView view(size_t slot) const;
  std::exception_ptr error(size_t slot) const;
  void adopt() noexcept;
};

} // namespace luxir
