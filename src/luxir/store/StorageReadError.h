// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ReadSource.h"
#include "cache/CacheOptions.h"
#include "luxir/util/ApiError.h"

namespace luxir {

// This read has spent its retry budget. A subsequent operation may attempt it again.
class ReadRetryExhaustedError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class StorageReadExpiredError final : public ApiError {
  ReadIdentity fileIdentity;
  std::error_code sourceCode;
  std::exception_ptr original; // Preserves the source failure after crossing the API boundary.
public:
  StorageReadExpiredError(const ReadExpiredError& error, std::exception_ptr original);
  const ReadIdentity& identity() const noexcept { return fileIdentity; }
  std::error_code sourceError() const noexcept { return sourceCode; }
  const std::exception_ptr& cause() const noexcept { return original; }
};

class CacheMemoryLimitError final : public ResourceExhaustedError {
  cache::CacheFullError failure; // All six numeric/scan diagnostics survive API conversion.
  std::exception_ptr original;
public:
  CacheMemoryLimitError(const cache::CacheFullError& error, std::exception_ptr original);
  const cache::CacheFullError& details() const noexcept { return failure; }
  const std::exception_ptr& cause() const noexcept { return original; }
};

// Convert only storage protocol errors, after the core has classified retries and terminal expiry.
std::exception_ptr storageReadError(std::exception_ptr error) noexcept;
[[noreturn]] void rethrowStorageReadError(); // Called from a facade catch block.

} // namespace luxir
