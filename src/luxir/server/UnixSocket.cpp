// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "UnixSocket.h"

#include <cerrno>
#include <charconv>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <system_error>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace luxir {
namespace {

std::runtime_error socketError(const std::string& path, std::string_view what, int error = 0) {
  std::string message = std::format("unix socket {}: {}", path, what);
  if (error) message += ": " + std::generic_category().message(error);
  return std::runtime_error(message);
}

// Whether connect() shows that nothing is listening on the socket at `path`.
// Any other outcome, including a full backlog or no permission, is treated as a
// live socket.
bool isStale(const std::string& path) {
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) throw socketError(path, "cannot create a probe socket", errno);
  // Non-blocking: a live server with a full backlog must not stall startup.
  ::fcntl(fd, F_SETFL, O_NONBLOCK);
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.data(), path.size());  // length checked by unixSocketPath
  int result = ::connect(fd, (const sockaddr*)&address, sizeof(address));
  int error = result == 0 ? 0 : errno;
  ::close(fd);
  return error == ECONNREFUSED;
}

} // namespace

std::string unixSocketPath(std::string_view value) {
  std::string_view path = value;
  if (path.starts_with("unix:")) {
    path.remove_prefix(5);
    if (path.starts_with("//")) {
      path.remove_prefix(2);
      if (!path.starts_with('/')) {
        throw std::invalid_argument(std::format("unix socket {}: unix:// takes an absolute path "
                                                "(unix:///path/to/socket)", value));
      }
    }
  }
  if (path.empty()) throw std::invalid_argument(std::format("unix socket {}: empty path", value));
  if (path.size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::invalid_argument(std::format("unix socket {}: path is {} bytes, the limit is {}",
                                            value, path.size(), sizeof(sockaddr_un::sun_path) - 1));
  }
  // gRPC parses the address as a URI, which would decode or cut the path here.
  if (path.find_first_of("?#%") != std::string_view::npos) {
    throw std::invalid_argument(std::format("unix socket {}: path may not contain '?', '#' or '%'", value));
  }
  return std::string(path);
}

std::string unixSocketAddress(const std::string& path) {
  return (path.starts_with('/') ? "unix://" : "unix:") + path;
}

mode_t unixSocketMode(std::string_view value) {
  unsigned mode = 0;
  auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), mode, 8);
  if (error != std::errc() || end != value.data() + value.size() || mode > 0777) {
    throw std::invalid_argument(std::format("unix socket mode '{}' is not an octal mode up to 0777", value));
  }
  return (mode_t)mode;
}

void prepareUnixSocket(const std::string& path) {
  auto parent = std::filesystem::path(path).parent_path();
  if (parent.empty()) parent = ".";
  struct stat info{};
  if (::stat(parent.c_str(), &info) != 0) {
    throw socketError(path, std::format("cannot use parent directory {}", parent.string()), errno);
  }
  if (!S_ISDIR(info.st_mode)) {
    throw socketError(path, std::format("parent {} is not a directory", parent.string()));
  }
  if (::access(parent.c_str(), W_OK | X_OK) != 0) {
    throw socketError(path, std::format("parent directory {} is not writable", parent.string()), errno);
  }

  if (::lstat(path.c_str(), &info) != 0) {
    if (errno == ENOENT) return;
    throw socketError(path, "cannot stat", errno);
  }
  if (!S_ISSOCK(info.st_mode)) {
    throw socketError(path, "exists and is not a socket; refusing to remove it");
  }
  if (!isStale(path)) throw socketError(path, "is in use by another process");
  if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
    throw socketError(path, "cannot remove the stale socket", errno);
  }
}

UnixSocketFile UnixSocketFile::claim(const std::string& path, mode_t mode) {
  struct stat info{};
  if (::lstat(path.c_str(), &info) != 0) throw socketError(path, "cannot stat", errno);
  if (::chmod(path.c_str(), mode) != 0) throw socketError(path, "cannot set permissions", errno);
  return UnixSocketFile(path, info.st_dev, info.st_ino);
}

void UnixSocketFile::remove() const {
  struct stat info{};
  if (::lstat(path.c_str(), &info) == 0 && info.st_dev == device && info.st_ino == inode) {
    ::unlink(path.c_str());
  }
}

} // namespace luxir
