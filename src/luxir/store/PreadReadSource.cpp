// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "PreadReadSource.h"
#include "FSReadHandle.h"

#include <cerrno>
#include <limits>
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace luxir {

PreadReadSource::PreadReadSource(const std::filesystem::path& path, std::shared_ptr<ReadIOPool> pool,
                               ReadIdentity identity, PreadOptions options)
    : pool(std::move(pool)), options(options) {
  if (!this->pool || !identity.version.empty() || options.retryDelay.count() < 0) {
    throw std::invalid_argument("invalid pread source options or identity");
  }
  file = FSReadHandle::open(path, std::move(identity), options.direct);
  if (!file) throw std::system_error(ENOENT, std::generic_category(), "open read source " + path.string());
}

PreadReadSource::PreadReadSource(std::shared_ptr<FSReadHandle> file, std::shared_ptr<ReadIOPool> pool,
                               PreadOptions options)
    : file(std::move(file)), pool(std::move(pool)), options(options) {
  if (!this->file || !this->pool || options.retryDelay.count() < 0) {
    throw std::invalid_argument("invalid held pread source");
  }
}

PreadReadSource::~PreadReadSource() = default;
uint64_t PreadReadSource::size() const { return file->size(); }
const ReadIdentity& PreadReadSource::identity() const { return file->identity(); }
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
      checkReadOp(op, file->size());
      uint64_t limit = (uint64_t)std::numeric_limits<off_t>::max();
      if (op.offset > limit || op.length > limit - op.offset) throw std::out_of_range("pread offset exceeds off_t");
      if (op.length) {
        if (!pool->enqueue([file = file, options = options, op, completion, i]() noexcept {
          std::exception_ptr failure;
          try {
            if (op.context) op.context->check();  // Queued past its reader's deadline: never started.
            file->read(op, options);
          } catch (...) { failure = std::current_exception(); }
          (*completion)(i, failure);
        })) throw std::system_error(EAGAIN, std::generic_category(), "read I/O queue is full");
        continue;
      }
    } catch (...) { error = std::current_exception(); }
    (*completion)(i, error);
  }
}

} // namespace luxir
