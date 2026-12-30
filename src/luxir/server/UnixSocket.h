// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Filesystem handling for the gRPC Unix domain socket listener.

#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>

namespace luxir {

// The filesystem path named by `value`: a plain path, "unix:path" or
// "unix:///absolute/path".  Throws std::invalid_argument for a path that cannot
// be bound or that gRPC would read differently from what was written.
std::string unixSocketPath(std::string_view value);

// The gRPC listening address for a path returned by unixSocketPath().
std::string unixSocketAddress(const std::string& path);

// Permission bits from an octal string such as "0660".  Throws
// std::invalid_argument.
mode_t unixSocketMode(std::string_view value);

// Makes `path` ready to bind: the parent must be a writable directory, and a
// socket left by a dead process is removed.  Throws std::runtime_error if the
// path holds anything else, or a socket that still accepts connections (gRPC
// would otherwise unlink it and silently take the name over).
void prepareUnixSocket(const std::string& path);

// A bound socket file.  remove() unlinks the path only while it still names that
// file, so shutting down does not delete a successor's socket.
class UnixSocketFile {
  std::string path;
  dev_t device;
  ino_t inode;

  UnixSocketFile(std::string path, dev_t device, ino_t inode)
    : path(std::move(path)), device(device), inode(inode) {}

public:
  // Sets the permissions of the socket just bound at `path`.  Throws
  // std::runtime_error.
  static UnixSocketFile claim(const std::string& path, mode_t mode);
  void remove() const;
};

} // namespace luxir
