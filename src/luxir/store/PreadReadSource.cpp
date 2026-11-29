// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "PreadReadSource.h"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace luxir {

struct PreadReadSource::File {
  int fd = -1;
  uint64_t bytes = 0;
  ReadIdentity identity;
  PreadOptions options;
  std::mutex directMutex;
  bool direct = false;  // Protected by directMutex after construction.

  ~File() { if (fd >= 0) ::close(fd); }

  void buffered() {
#ifdef O_DIRECT
    std::lock_guard lock(directMutex);
    if (!direct) return;
    int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags & ~O_DIRECT) < 0) {
      throw std::system_error(errno, std::generic_category(), "disable O_DIRECT");
    }
    direct = false;
#endif
  }

  void read(ReadOp op) {
    uint64_t completed = 0;
    uint32_t retries = 0;
    bool triedBuffered = false;
    while (completed < op.length) {
      size_t count = (size_t)std::min(op.length - completed, (uint64_t)std::numeric_limits<ssize_t>::max());
      ssize_t n = ::pread(fd, op.dest + completed, count, (off_t)(op.offset + completed));
      if (n > 0) { completed += (uint64_t)n; continue; }
      if (!n) throw std::runtime_error("premature EOF in immutable read source");
      int error = errno;
      if (error == EINTR) continue;
      if ((error == EINVAL || error == EOPNOTSUPP) && options.direct && !triedBuffered) {
        triedBuffered = true;
        buffered();
        continue;
      }
      if ((error == EAGAIN || error == ETIMEDOUT || error == EBUSY) && retries < options.transientRetries) {
        ++retries;
        std::this_thread::sleep_for(options.retryDelay);
        continue;
      }
      std::rethrow_exception(readSourceError(identity, error));
    }
  }
};

PreadReadSource::PreadReadSource(const std::filesystem::path& path, std::shared_ptr<ReadIOPool> pool,
                               ReadIdentity identity, PreadOptions options)
    : file(std::make_shared<File>()), pool(std::move(pool)) {
  if (!this->pool || !identity.version.empty() || options.retryDelay.count() < 0) {
    throw std::invalid_argument("invalid pread source options or identity");
  }
  file->options = options;
  int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
  if (options.direct) flags |= O_DIRECT;
#endif
  file->fd = ::open(path.c_str(), flags);
#ifdef O_DIRECT
  if (file->fd < 0 && options.direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
    flags &= ~O_DIRECT;
    file->fd = ::open(path.c_str(), flags);
  }
  file->direct = (flags & O_DIRECT) != 0;
#endif
  if (file->fd < 0) throw std::system_error(errno, std::generic_category(), "open read source " + path.string());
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
  file->identity = std::move(identity);
}

PreadReadSource::~PreadReadSource() = default;
uint64_t PreadReadSource::size() const { return file->bytes; }
const ReadIdentity& PreadReadSource::identity() const { return file->identity; }
ReadSource::Shape PreadReadSource::shape() const { return {256 * 1024, 0, pool->concurrency()}; }

void PreadReadSource::read(std::span<const ReadOp> ops, ReadDone done) noexcept {
  std::shared_ptr<ReadDone> completion;
  try { completion = std::make_shared<ReadDone>(done); }
  catch (...) {
    auto error = std::current_exception();
    for (size_t i = 0; i < ops.size(); ++i) done(i, error);
    return;
  }
  for (size_t i = 0; i < ops.size(); ++i) {
    std::exception_ptr error;
    try {
      ReadOp op = ops[i];
      checkReadOp(op, file->bytes);
      uint64_t limit = (uint64_t)std::numeric_limits<off_t>::max();
      if (op.offset > limit || op.length > limit - op.offset) throw std::out_of_range("pread offset exceeds off_t");
      if (op.length) {
        if (!pool->enqueue([file = file, op, completion, i]() noexcept {
          std::exception_ptr failure;
          try { file->read(op); } catch (...) { failure = std::current_exception(); }
          (*completion)(i, failure);
        })) throw std::system_error(EAGAIN, std::generic_category(), "read I/O queue is full");
        continue;
      }
    } catch (...) { error = std::current_exception(); }
    (*completion)(i, error);
  }
}

} // namespace luxir
