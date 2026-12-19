// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/util/ApiError.h"

namespace luxir {

// Output failures can leave append-only values partially written. Indexing
// must discard the in-progress segment instead of reusing its streams.
class FileIOException : public ApiError {
public:
  // Internal I/O failures name paths and OS errors: their text stays in the log.
  explicit FileIOException(const std::string& message)
      : ApiError(ErrorKind::INTERNAL, "internal", message) { redact = true; }
  FileIOException(ErrorKind kind, std::string code, const std::string& message)
      : ApiError(kind, std::move(code), message) { redact = kind == ErrorKind::INTERNAL; }
};

// Preserve errno when the caller can recover from disk space exhaustion.
class FileSystemIOError : public FileIOException {
public:
  const int errorNumber;
  FileSystemIOError(const std::string& message, int errorNumber)
      : FileIOException(message), errorNumber(errorNumber) {}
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
  explicit PublicationOutcomeUnknown(const std::string& message)
      : FileIOException(ErrorKind::INTERNAL, "publication_unknown", message) {}
};

class PublicationNotDurable : public FileIOException {
public:
  explicit PublicationNotDurable(ErrorInfo cause)
      : FileIOException(cause.kind, std::move(cause.code), cause.message) {}
};

}
