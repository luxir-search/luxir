// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdio>
#include "ApiError.h"
#include "log.h"

namespace luxir {

// What a failed request named, for its log line.  Borrowed: the views are read
// only during the call.
struct ErrorContext {
  std::string_view operation;
  std::string_view tenant;
  std::string_view collection;
  std::string_view requestId;
};

// One line per failure, with the request's context.  Internal failures are
// errors; rejections and resource limits are warnings, rate-limited since
// clients can cause them in storms.  Diagnostics never keep the caller from
// completing the failed request or releasing its resources: this does not
// throw.
inline void logError(const ErrorInfo& error, ErrorContext context,
                     std::string_view description = "Request failed") noexcept {
  try {
    if (error.kind == ErrorKind::INTERNAL || error.kind == ErrorKind::UNKNOWN) {
      LOG_ERROR("{}: operation={} tenant={} collection={} request_id={} code={} message={}", description,
                context.operation, context.tenant, context.collection, context.requestId, error.code,
                error.message);
    } else {
      LOG_LIMITED(LOG_WARN, "{}: operation={} tenant={} collection={} request_id={} code={} message={}",
                  description, context.operation, context.tenant, context.collection, context.requestId,
                  error.code, error.message);
    }
  } catch (...) {
    std::fputs("luxir: failed to log an error\n", stderr);
  }
}

// Only inside a catch block.  Classification can allocate too; if it fails,
// a fixed line still records that a request failed.
inline void logCurrentException(ErrorContext context) noexcept {
  try {
    logError(currentExceptionInfo(ErrorKind::INTERNAL), context);
  } catch (...) {
    std::fputs("luxir: exception reporting failed\n", stderr);
  }
}

} // namespace luxir
