// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "FSReadHandle.h"
#include "PreadReadSource.h"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace luxir {

std::shared_ptr<ReadIOPool> FSReadContext::pool() {
  std::lock_guard lock(mutex);
  if (!ioPool) ioPool = std::make_shared<ReadIOPool>(threads);
  return ioPool;
}

void FSReadContext::setThreads(uint32_t count) {
  if (!count) throw std::invalid_argument("read pool needs threads");
  std::lock_guard lock(mutex);
  if (ioPool && count != threads) throw std::logic_error("read pool size is fixed once a source is open");
  threads = count;
}

FSReadHandle::~FSReadHandle() { if (fd >= 0) ::close(fd); }

std::shared_ptr<FSReadHandle> FSReadHandle::open(const std::filesystem::path& path, ReadIdentity identity, bool direct) {
  if (!identity.version.empty()) throw std::invalid_argument("file version must come from the opened descriptor");
  auto file = std::shared_ptr<FSReadHandle>(new FSReadHandle());
  file->requestedDirect = direct;
  int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
  if (direct) flags |= O_DIRECT;
#endif
  file->fd = ::open(path.c_str(), flags);
#ifdef O_DIRECT
  if (file->fd < 0 && direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
    flags &= ~O_DIRECT;
    file->fd = ::open(path.c_str(), flags);
  }
  file->direct = (flags & O_DIRECT) != 0;
#endif
  if (file->fd < 0) {
    if (errno == ENOENT) return {};
    throw std::system_error(errno, std::generic_category(), "open read source " + path.string());
  }
#if defined(__APPLE__)
  if (direct) file->direct = ::fcntl(file->fd, F_NOCACHE, 1) == 0;
#endif
  struct stat info;
  if (::fstat(file->fd, &info) < 0) throw std::system_error(errno, std::generic_category(), "stat read source");
  if (!S_ISREG(info.st_mode) || info.st_size < 0) throw std::invalid_argument("read source requires a regular file");
  file->bytes = (uint64_t)info.st_size;
#if defined(__APPLE__)
  auto changed = info.st_ctimespec;
#else
  auto changed = info.st_ctim;
#endif
  identity.version = std::to_string((uint64_t)info.st_dev) + ":" + std::to_string((uint64_t)info.st_ino)
      + ":" + std::to_string(changed.tv_sec) + ":" + std::to_string(changed.tv_nsec)
      + ":" + std::to_string(file->bytes);
  file->fileIdentity = std::move(identity);
  return file;
}

bool FSReadHandle::isDirect() const { std::lock_guard lock(directMutex); return direct; }

void FSReadHandle::useBuffered() {
  std::lock_guard lock(directMutex);
  if (!direct) return;
#if defined(__APPLE__)
  if (::fcntl(fd, F_NOCACHE, 0) < 0) throw std::system_error(errno, std::generic_category(), "disable F_NOCACHE");
#elif defined(O_DIRECT)
  int flags = ::fcntl(fd, F_GETFL);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags & ~O_DIRECT) < 0) {
    throw std::system_error(errno, std::generic_category(), "disable O_DIRECT");
  }
#endif
  direct = false;
}

void FSReadHandle::read(ReadOp op, const PreadOptions& options) {
  uint64_t completed = 0;
  uint32_t retries = 0;
  bool triedBuffered = false;
  while (completed < op.length) {
    size_t count = (size_t)std::min(op.length - completed, (uint64_t)std::numeric_limits<ssize_t>::max());
    if (op.context) op.context->requests.fetch_add(1, std::memory_order_relaxed);
    ssize_t n = ::pread(fd, op.dest + completed, count, (off_t)(op.offset + completed));
    if (n > 0) {
      completed += (uint64_t)n;
      if (op.context) op.context->bytes.fetch_add((uint64_t)n, std::memory_order_relaxed);
      continue;
    }
    if (!n) throw std::runtime_error("premature EOF in immutable read source");
    int error = errno;
    if (error == EINTR) continue;
    if ((error == EINVAL || error == EOPNOTSUPP) && requestedDirect && !triedBuffered) {
      triedBuffered = true; useBuffered(); continue;
    }
    if ((error == EAGAIN || error == ETIMEDOUT || error == EBUSY) && retries < options.transientRetries) {
      ++retries; std::this_thread::sleep_for(options.retryDelay); continue;
    }
    std::rethrow_exception(readSourceError(fileIdentity, error));
  }
}

} // namespace luxir
