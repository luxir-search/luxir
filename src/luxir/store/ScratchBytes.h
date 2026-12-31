// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include "FileIOException.h"
#include "luxir/util/Signal.h"

namespace luxir {

// The next attempt creates a new private file. EOF within an admitted range
// means this file was truncated; an out-of-range request is a caller error.
class ScratchReadError : public FileIOException {
  static bool transient(int error) {
    return !error || error == EIO || error == ESTALE || error == EAGAIN || error == EBUSY || error == ETIMEDOUT;
  }
public:
  int error;
  ScratchReadError(const std::filesystem::path& dir, int error)
      : FileIOException(transient(error) ? ErrorKind::UNAVAILABLE : ErrorKind::INTERNAL,
                        "merge_scratch_read", "scratch read in " + dir.string() + ": "
                        + (error ? std::string(strerror(error)) + " (errno " + std::to_string(error) + ")"
                                 : "premature EOF")), error(error) {
    redact = true;  // names the scratch directory: clients get the kind and code
  }
};

// A task owns the descriptor from the first spill through its last offset read.
// Readers supply their own buffers and can independently traverse sealed ranges.
class ScratchBytes {
  std::filesystem::path dir;
  size_t ramLimit, writeBuffer;
  std::vector<char> ram, pending;
  int fd = -1;
  std::string temporaryName;
  uint64_t total = 0;
  bool sealed = false, failed = false;

  static bool spaceExhausted(int error) { return error == ENOSPC || error == EDQUOT; }

  [[noreturn]] void fail(const char* operation, int error) const {
    auto message = "scratch " + std::string(operation) + " in " + dir.string() + ": " + strerror(error);
    if (spaceExhausted(error)) {
      ResourceExhaustedError full(message, "merge_scratch_full");
      full.redact = true;  // names the scratch directory: clients get the kind and code
      throw full;
    }
    throw FileIOException(message);
  }
  void open() {
    if (dir.empty()) throw ResourceExhaustedError("scratch exceeds its RAM reservation", "index_sort_order_budget");
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    if (error) fail("create directory", error.value());
#ifdef O_TMPFILE
    if (!Signal::emit("scratchUseNamedFile")) {
      fd = ::open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
      if (fd < 0 && spaceExhausted(errno)) fail("create", errno);
    }
#endif
    if (fd >= 0) return;
    temporaryName = (dir / ".luxir-scratch-XXXXXX").string();
    fd = mkostemp(temporaryName.data(), O_CLOEXEC);
    if (fd < 0) {
      int error = errno;
      temporaryName.clear();
      fail("create", error);
    }
    Signal::emit("scratchNamedFile", &temporaryName);
    if (::unlink(temporaryName.c_str()) != 0) fail("unlink", errno);
    temporaryName.clear();
  }
  void writeAll(std::span<const char> bytes) {
    while (!bytes.empty()) {
      size_t count = bytes.size();
      if (auto* error = (const int*)Signal::emit("scratchWrite", &fd, &count))
        fail("write", *error);
      ssize_t n = ::write(fd, bytes.data(), std::min(count, bytes.size()));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) fail("write", n ? errno : EIO);
      bytes = bytes.subspan((size_t)n);
    }
  }
  void flush() {
    writeAll(pending);
    pending.clear();
  }

public:
  static constexpr size_t WRITE_BUFFER_BYTES = 1 << 20;
  ScratchBytes(std::filesystem::path dir, size_t ramLimit, size_t writeBuffer = WRITE_BUFFER_BYTES)
      : dir(std::move(dir)), ramLimit(ramLimit), writeBuffer(writeBuffer) {}
  ScratchBytes(const ScratchBytes&) = delete;
  ScratchBytes& operator=(const ScratchBytes&) = delete;
  ~ScratchBytes() {
    if (!temporaryName.empty()) ::unlink(temporaryName.c_str());
    if (fd >= 0) ::close(fd);
  }
  uint64_t size() const { return total; }
  size_t ramBytes() const { return ram.capacity() + pending.capacity(); }
  bool spilled() const { return fd >= 0; }

  // Peak vector capacity during the next append, including growth overlap.
  size_t appendPeak(size_t length) const {
    if (spilled() || total > ramLimit || length > ramLimit - total)
      return std::max(ram.capacity(), writeBuffer);
    size_t needed = (size_t)total + length;
    if (needed <= ram.capacity()) return ram.capacity();
    return ram.capacity() + std::min(ramLimit, std::max({needed, (size_t)4096, ram.capacity() * 2}));
  }
  uint64_t append(std::string_view bytes) { return append(bytes, [](size_t) { return true; }); }

  uint64_t append(std::string_view bytes, auto admitPeak) {
    if (sealed || failed || bytes.size() > (uint64_t)INT64_MAX - total) throw std::length_error("invalid scratch append");
    failed = true;
    auto offset = total;
    bool resident = !spilled() && bytes.size() <= ramLimit - ram.size() && admitPeak(appendPeak(bytes.size()));
    if (resident) {
      if (ram.size() + bytes.size() > ram.capacity()) ram.reserve(appendPeak(bytes.size()) - ram.capacity());
      ram.insert(ram.end(), bytes.begin(), bytes.end());
    } else {
      if (!spilled()) {
        if (dir.empty() || !admitPeak(std::max(ram.capacity(), writeBuffer)))
          throw ResourceExhaustedError("scratch exceeds its RAM reservation", "index_sort_order_budget");
        open();
        writeAll(ram);
        std::vector<char>().swap(ram);
        pending.reserve(writeBuffer);
      }
      if (bytes.size() > writeBuffer - pending.size()) flush();
      if (bytes.size() >= writeBuffer) writeAll(bytes);
      else pending.insert(pending.end(), bytes.begin(), bytes.end());
    }
    failed = false;
    total += bytes.size();
    return offset;
  }

  void finish() {
    if (failed || sealed) throw FileIOException("invalid scratch seal");
    failed = true;
    if (spilled()) flush();
    std::vector<char>().swap(pending);
    sealed = true;
    failed = false;
  }
  void read(uint64_t offset, std::span<char> out) const {
    if (!sealed || offset > total || out.size() > total - offset) throw std::out_of_range("invalid scratch read");
    if (out.empty()) return;
    if (!spilled()) {
      memcpy(out.data(), ram.data() + offset, out.size());
      return;
    }
    while (!out.empty()) {
      size_t count = out.size();
      Signal::emit("scratchRead", (void*)this, &count, (void*)&fd);
      ssize_t n = ::pread(fd, out.data(), std::min(count, out.size()), (off_t)offset);
      if (n < 0 && errno == EINTR) continue;
      if (n < 0 && spaceExhausted(errno)) fail("read", errno);
      if (n <= 0) throw ScratchReadError(dir, n < 0 ? errno : 0);
      out = out.subspan((size_t)n);
      offset += (size_t)n;
    }
  }
};

} // namespace luxir
