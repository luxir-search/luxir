// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "StorageReadError.h"
#include <format>

namespace luxir {

StorageReadExpiredError::StorageReadExpiredError(const ReadExpiredError& error, std::exception_ptr original)
    : ApiError(ErrorKind::UNAVAILABLE, "storage_read_expired",
        std::format("opened storage file expired: backend={}, namespace={}, incarnation={}, version={}, error={}: {}",
          error.identity().backend, error.identity().nameSpace, error.identity().incarnation,
          error.identity().version, error.code().value(), error.what())),
      fileIdentity(error.identity()), sourceCode(error.code()), original(std::move(original)) {}

CacheMemoryLimitError::CacheMemoryLimitError(const cache::CacheFullError& error, std::exception_ptr original)
    : ResourceExhaustedError(error.what(), "cache_memory_limit"), failure(error), original(std::move(original)) {}

std::exception_ptr storageReadError(std::exception_ptr error) noexcept {
  if (!error) return {};
  try {
    try { std::rethrow_exception(error); }
    catch (const ReadExpiredError& expired) { throw StorageReadExpiredError(expired, error); }
    catch (const cache::CacheFullError& full) { throw CacheMemoryLimitError(full, error); }
    catch (const ReadAbandonedError& abandoned) {
      // Classified like the request's other waits: a cancelled one ends as a cancelled term read
      // does, and a deadline as a min_commit timeout does.
      if (abandoned.cancelled) throw RequestError("request cancelled");
      throw ApiError(ErrorKind::UNAVAILABLE, "deadline_exceeded", "storage reads did not finish before the request deadline");
    }
    catch (...) { return error; }
  } catch (...) { return std::current_exception(); }
}

void rethrowStorageReadError() { std::rethrow_exception(storageReadError(std::current_exception())); }

} // namespace luxir
