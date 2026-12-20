// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/util/ApiError.h"

namespace luxir {

// Output failures can leave append-only values partially written. Indexing
// must discard the in-progress segment instead of reusing its streams.
class FileIOException : public ApiError {
public:
  // FRESH_OUTPUT: the same work can succeed later on a new private output file. The store stopped
  // answering within its retry budget, or it lost a multipart completion and then showed no object at
  // that name. The failed name stays unknown and is never written again.
  enum class Retry { NEVER, FRESH_OUTPUT };
  Retry retry = Retry::NEVER; // A hint for whoever owns the failed output. Only a private output file sets it.

  // Internal I/O failures name paths and OS errors: their text stays in the log.
  explicit FileIOException(const std::string& message, Retry retry = Retry::NEVER)
      : ApiError(ErrorKind::INTERNAL, "internal", message), retry(retry) { redact = true; }
  FileIOException(ErrorKind kind, std::string code, const std::string& message, Retry retry = Retry::NEVER)
      : ApiError(kind, std::move(code), message), retry(retry) { redact = kind == ErrorKind::INTERNAL; }
};

// Preserve errno when the caller can recover from disk space exhaustion.
class FileSystemIOError : public FileIOException {
public:
  const int errorNumber;
  FileSystemIOError(const std::string& message, int errorNumber)
      : FileIOException(message), errorNumber(errorNumber) {
    // A full disk passes once space is freed: say so, so clients retry.
    if (errorNumber == ENOSPC || errorNumber == EDQUOT) {
      kind = ErrorKind::UNAVAILABLE;
      code = "disk_full";
    }
  }
};

bool isFileSpaceError(const std::exception_ptr& error);

// The kernel reported EIO: unlike resource or permission failures, this
// makes the file suspect even when no checksum could be computed.
class FileEIOError : public FileIOException {
public:
  explicit FileEIOError(const std::string& message)
      : FileIOException(ErrorKind::INTERNAL, "file_eio", message) {}
};

class StorageMemoryLimitError : public FileIOException {
public:
  StorageMemoryLimitError()
      : FileIOException(ErrorKind::RESOURCE_EXHAUSTED, "storage_memory_limit", "RAM storage memory limit exceeded") {}
};

// Publication outcome and client error classification are independent.
class PublicationNotApplied : public FileIOException {
public:
  explicit PublicationNotApplied(ErrorInfo cause)
      : FileIOException(cause.kind, std::move(cause.code), cause.message) {}
};

class PublicationOutcomeUnknown : public FileIOException {
public:
  explicit PublicationOutcomeUnknown(const std::string& message, Retry retry = Retry::NEVER)
      : FileIOException(ErrorKind::INTERNAL, "publication_unknown", message, retry) {}
};

class PublicationNotDurable : public FileIOException {
public:
  explicit PublicationNotDurable(ErrorInfo cause)
      : FileIOException(cause.kind, std::move(cause.code), cause.message) {}
};

}
