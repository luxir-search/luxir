// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ScratchFile.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "ApiError.h"
#include "Signal.h"

namespace luxir {

namespace {
[[noreturn]] void fail(const char* what, int error = errno) {
  auto message = std::string("ScratchFile: ") + what;
  if (error == ENOSPC) throw ResourceExhaustedError(message + ": " + std::strerror(error), "merge_scratch_full");
  throw std::system_error(error, std::generic_category(), message);
}
}  // namespace

ScratchFile::ScratchFile(const std::filesystem::path& dir, size_t bufferBytes)
    : buffer(bufferBytes == 0 ? 1 : bufferBytes) {
  if (dir.empty()) throw std::logic_error("ScratchFile: storage has no private temps");
  std::error_code error;
  std::filesystem::create_directories(dir, error);
  if (error) fail("create directory", error.value());
#ifdef O_TMPFILE
  fd = ::open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
  if (fd >= 0) return;
  if (errno == ENOSPC) fail("open");
#endif
  // The filesystem has no unnamed files.
  std::string path = (dir / ".luxir-scratch-XXXXXX").string();
  fd = ::mkostemp(path.data(), O_CLOEXEC);
  if (fd < 0) fail("mkostemp");
  if (::unlink(path.c_str()) != 0) {
    int unlinkError = errno;
    ::close(fd);
    fail("unlink", unlinkError);
  }
}

ScratchFile::~ScratchFile() {
  if (mapped != nullptr) ::munmap(mapped, mappedSize);
  if (fd >= 0) ::close(fd);
}

void ScratchFile::flush() {
  size_t done = 0;
  while (done < buffered) {
    size_t count = buffered - done;
    Signal::emit("scratchWrite", &fd, &count);
    ssize_t n = ::pwrite(fd, buffer.data() + done, std::min(count, buffered - done), (off_t)(written + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      fail("pwrite");
    }
    done += (size_t)n;
  }
  written += buffered;
  buffered = 0;
}

void ScratchFile::append(const void* data, size_t bytes) {
  if (mapped != nullptr) throw std::logic_error("ScratchFile: append after map");
  auto* src = (const std::byte*)data;
  while (bytes > 0) {
    size_t take = std::min(bytes, buffer.size() - buffered);
    std::memcpy(buffer.data() + buffered, src, take);
    buffered += take;
    src += take;
    bytes -= take;
    if (buffered == buffer.size()) flush();
  }
}

std::span<const std::byte> ScratchFile::map() {
  if (mapped == nullptr) {
    flush();
    buffer = {};
    if (written == 0) return {};
    mappedSize = (size_t)written;
    void* p = ::mmap(nullptr, mappedSize, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) fail("mmap");
    mapped = p;
  }
  return {(const std::byte*)mapped, mappedSize};
}

}  // namespace luxir
